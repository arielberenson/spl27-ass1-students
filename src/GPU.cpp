#include "GPU.h"
#include "MemoryBlock.h"
#include "Request.h"
#include <stdexcept>

GPU::GPU(std::size_t blocksNum, std::size_t blockSize)
    : blocksNum(blocksNum),
      blockSize(blockSize),
      memory(blocksNum, nullptr),
      totalReserved(0),
      reservations(),
      evictions(0),
      modelIds(blocksNum),
      prefixKeys(blocksNum),
      cacheHits(0){
}

GPU::~GPU() {
    for (MemoryBlock* block : memory) {
        delete block;
    }
}

GPU::GPU(const GPU& other)
    : blocksNum(other.blocksNum),
      blockSize(other.blockSize),
      memory(other.blocksNum, nullptr),
      totalReserved(other.totalReserved),
      reservations(other.reservations),
      evictions(other.evictions),
      modelIds(other.modelIds),
      prefixKeys(other.prefixKeys),
      cacheHits(other.cacheHits) {

    for (size_t i = 0; i < blocksNum; i++) {
        if (other.memory[i] != nullptr) {
            memory[i] = other.memory[i]->clone();

            for (int j = 0; j < other.memory[i]->getRefCount(); j++) {
                memory[i]->acquire();
            }
        }
    }
}

GPU& GPU::operator=(const GPU& other) {
    if (this == &other)
        return *this;

    GPU temp(other);

    return *this = std::move(temp);
}

GPU::GPU(GPU&& other) : 
    blocksNum(other.blocksNum),
    blockSize(other.blockSize),
    memory(std::move(other.memory)),
    totalReserved(other.totalReserved),
    reservations(std::move(other.reservations)),
    evictions(other.evictions),
    modelIds(std::move(other.modelIds)),
    prefixKeys(std::move(other.prefixKeys)),
    cacheHits(other.cacheHits){
    other.blocksNum = 0;
    other.blockSize = 0;
    other.totalReserved = 0;
    other.evictions = 0;
    other.cacheHits = 0;
}

GPU& GPU::operator=(GPU&& other){
    if (this == &other)
        return *this;
    for (MemoryBlock* block : memory){
        delete block;
    }
    blocksNum = other.blocksNum;
    blockSize = other.blockSize;
    memory = std::move(other.memory);
    totalReserved = other.totalReserved;
    reservations = std::move(other.reservations);
    evictions = other.evictions;
    modelIds = std::move(other.modelIds);
    prefixKeys = std::move(other.prefixKeys);
    cacheHits = other.cacheHits;
    other.blocksNum = 0;
    other.blockSize = 0;
    other.totalReserved = 0;
    other.evictions = 0;
    other.cacheHits = 0;
    return *this;
}

std::size_t GPU::getBlocksForMemory(std::size_t memory) const{
    size_t q = memory / blockSize;
    return memory % blockSize == 0 ? q : q + 1;
}

int GPU::readFromBlock(std::size_t blockId, std::size_t offset) const{
    return memory[blockId]->readFromBlock(offset);
}

void GPU::writeToBlock(std::size_t blockId, std::size_t offset, int value){
    memory[blockId]->writeToBlock(offset, value);
}

std::size_t GPU::getBlockSize() const {
    return blockSize;
}


void GPU::acquire(std::size_t slot) {
    if (!prefixKeys[slot].empty()) {
        cacheHits++;
    }

    memory[slot]->acquire();
}

std::size_t GPU::availableSlots() const {
    size_t activeBlocks = 0;

    for (const MemoryBlock* block : memory) {
        if (block != nullptr && block->getRefCount() > 0)
            activeBlocks++;
    }
    return blocksNum - activeBlocks - totalReserved;
}

bool GPU::isIdle(std::size_t slot) const {
    return memory[slot] != nullptr &&
           memory[slot]->getRefCount() == 0;
}

void GPU::reserve(std::size_t n, const Request& request){
    reservations[request.getId()] += n;
    totalReserved+=n;
}

void GPU::unreserve(std::size_t n, const Request& request) {
    int id = request.getId();
    if (reservations[id] >= n) {
        reservations[id] -= n;
        totalReserved -= n;
    }
    if (reservations[id] == 0)
        reservations.erase(id);
}

void GPU::addMemoryBlock(const GenerativeRequest& request, std::size_t slot){
    memory[slot] = new KVBlock(blockSize);
}

void GPU::addMemoryBlock(const EmbeddingRequest& request, std::size_t slot){
    memory[slot] = new EmbeddingWorkspace(blockSize);
}

std::size_t GPU::allocateBlock(const Request& request){
    if (reservations[request.getId()] == 0) {
        throw std::logic_error("No reservation");
    }
    size_t toAllocate = blocksNum;
    for (size_t i=0;i<blocksNum && toAllocate==blocksNum;i++){
        if (memory[i] == nullptr){
            toAllocate = i;
        }
    }
    if (toAllocate == blocksNum){
        for (size_t i=0;i<blocksNum && toAllocate==blocksNum;i++){
            if (memory[i]->getRefCount() == 0){
                toAllocate = i; 
                deleteBlock(i);
                evictions++;
            }
        }
    }
    if (toAllocate == blocksNum) {
        throw std::logic_error("No available slot");
    }
    request.allocateOneBlock(*this, toAllocate);
    acquire(toAllocate);
    unreserve(1, request);
    return toAllocate;

}

void GPU::release(std::size_t slot) {
    IdleAction action = memory[slot]->release();
    if (memory[slot]->getRefCount() == 0){
        if (action == IdleAction::Destroy || prefixKeys[slot].empty())
            deleteBlock(slot);
    }
}

void GPU::assignPrefixToBlock(
    std::size_t block,
    const std::vector<std::string>& prefixTokens,
    const std::string& modelId) {

    for (size_t i = 0; i < blocksNum; i++) {
        if (i != block &&
            memory[i] != nullptr &&
            modelIds[i] == modelId &&
            prefixKeys[i] == prefixTokens) {
            return;
        }
    }
    modelIds[block] = modelId;
    prefixKeys[block] = prefixTokens;
}

PrefixMatch GPU::findLongestCachedPrefix(
    const std::string& modelId,
    std::size_t embeddingSize,
    const std::vector<std::string>& promptTokens) const{
    
    PrefixMatch result{0, {}};
    size_t tokensPerBlock = blockSize / embeddingSize;
    
    // Outer loop: generate prefixes
    size_t n = tokensPerBlock;
    std::vector<std::string> prefix;
    bool found = true;
    bool foundNextBlock = false;
    while (found && n <= promptTokens.size()) {
        prefix = std::vector<std::string>(promptTokens.begin(), 
        promptTokens.begin() + n);
        foundNextBlock = false;
        for (size_t i=0;i<blocksNum && !foundNextBlock;i++){
            if (memory[i] != nullptr &&  modelIds[i] == modelId &&
            prefixKeys[i] == prefix) {
                result.matchedTokens+=tokensPerBlock;
                result.blockIds.push_back(i);
                foundNextBlock = true;
            }
        }
        found = foundNextBlock;
        n += tokensPerBlock;
    }

    return result;
}

void GPU::copyMemoryFromOtherGPU(
    const GPU& other,
    const std::vector<std::size_t>& blocks) {

    std::vector<bool> protectedSlots(blocksNum, false);
    std::vector<bool> alreadyExists(blocks.size(), false);

    for (size_t j = 0; j < blocks.size(); j++) {
        size_t slot = blocks[j];

        for (size_t i = 0; i < blocksNum; i++) {
            if (memory[i] != nullptr &&
                modelIds[i] == other.modelIds[slot] &&
                prefixKeys[i] == other.prefixKeys[slot]) {

                protectedSlots[i] = true;
                alreadyExists[j] = true;
                break;
            }
        }
    }
    for (size_t j = 0; j < blocks.size(); j++) {
        if (alreadyExists[j])
            continue;

        size_t slot = blocks[j];

        size_t toAllocate = blocksNum;
        for (size_t i=0;i<blocksNum && toAllocate==blocksNum;i++){
            if (memory[i] == nullptr){
                toAllocate = i;
            }
        }
        if (toAllocate == blocksNum){
            for (size_t i=0;i<blocksNum && toAllocate==blocksNum;i++){
                if (memory[i]->getRefCount() == 0 && !protectedSlots[i]){
                    toAllocate = i; 
                    deleteBlock(i);
                    evictions++;
                }
            }
        }
        if (toAllocate != blocksNum) {
            memory[toAllocate] = other.memory[slot]->clone();
            modelIds[toAllocate] = other.modelIds[slot];
            prefixKeys[toAllocate] = other.prefixKeys[slot];
            protectedSlots[toAllocate] = true;
        }
        else (toAllocate == blocksNum) {
            throw std::logic_error("No available slot for copying");
        }
    }
}

std::size_t GPU::getBlocksNum() const{
    return blocksNum;
};

std::size_t GPU::getBlockSize() const{
    return blockSize;
};

std::size_t GPU::getCacheHits() const{
    return cacheHits;
};
    
std::size_t GPU::getEvictions() const{
    return evictions;
};

int GPU::getRefCount(std::size_t slot) const{
    return memory[slot]->getRefCount();
};


void GPU::deleteBlock(std::size_t slot) {
    delete memory[slot];
    memory[slot] = nullptr;
    modelIds[slot].clear();
    prefixKeys[slot].clear();
}