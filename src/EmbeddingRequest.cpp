#include "Request.h"
#include "Model.h"
#include "GPU.h"

EmbeddingRequest::EmbeddingRequest(int id, const Model& model, int admissionCycle, std::string prompt)
    : Request(id, model, admissionCycle, prompt), finalEmbedding(), tokenIndex(0) {}

std::size_t EmbeddingRequest::getNeededMemory(const GPU& gpu) const{
    return 2 * model.getEmbeddingSize();
}
std::size_t EmbeddingRequest::getMaxNeededMemory() const{
    return 2 * model.getEmbeddingSize();
}
std::vector<std::string> EmbeddingRequest::getCacheableTokens() const{
    return std::vector<std::string>();
}
bool EmbeddingRequest::finished() const{
    return tokenIndex >= tokens.size();
}

Request* EmbeddingRequest::clone(const Model& model) const {
    EmbeddingRequest* copy = new EmbeddingRequest(id, model, admissionCycle, "");
    copy->tokens = tokens;
    copy->memoryBlocks = memoryBlocks;
    copy->reservedBlocks = reservedBlocks;
    copy->tokenIndex = tokenIndex;
    copy->finalEmbedding = finalEmbedding;
    return copy;
}

std::string EmbeddingRequest::getOutput() const {
    std::string result = "[";
    for (std::size_t i = 0; i < finalEmbedding.size(); ++i) {
        result += std::to_string(finalEmbedding[i]);
        if (i + 1 < finalEmbedding.size()) {
            result += ", ";
        }
    }
    result += "]";
    return result;
}


std::size_t EmbeddingRequest::getNeedToUnreserve() const{
    return reservedBlocks; 
}

void EmbeddingRequest::allocateOneBlock(GPU& gpu, std::size_t slot) const {
    gpu.addMemoryBlock(*this, slot);
}



void EmbeddingRequest::reserveMemory(GPU& gpu) {
    std::size_t blocksNeeded = gpu.getBlocksForMemory(getMaxNeededMemory());
    gpu.reserve(blocksNeeded, *this);
    reservedBlocks = blocksNeeded;
    for (std::size_t i = 0; i < blocksNeeded; ++i) {
        std::size_t slot = gpu.allocateBlock(*this);
        memoryBlocks.push_back(slot);
        reservedBlocks--;
    }
}


void EmbeddingRequest::act(GPU& gpu) {
    if (finished()) {
        return;
    }
    std::size_t embeddingSize = model.getEmbeddingSize();
    std::size_t blockSize = gpu.getBlockSize();


    std::vector<std::string> currentToken = {tokens[tokenIndex]};
    std::size_t scratchSlot = memoryBlocks[embeddingSize / blockSize]; 
    std::size_t scratchOffset = embeddingSize % blockSize;
    model.generateTokenEmbedding(currentToken, gpu, scratchSlot, scratchOffset); 
    for (std::size_t i = 0; i < embeddingSize; ++i) {
        std::size_t sumSlot = memoryBlocks[i / blockSize]; 
        std::size_t sumOffset = i % blockSize;

        int currentSum = gpu.readFromBlock(sumSlot, sumOffset); 
        int tokenVal = gpu.readFromBlock(scratchSlot, scratchOffset + i);
        gpu.writeToBlock(sumSlot, sumOffset, currentSum + tokenVal);
    }
    tokenIndex++;

    if (finished()) {
        finalEmbedding.resize(embeddingSize);
        int count = static_cast<int>(tokens.size());
        for (std::size_t i = 0; i < embeddingSize; ++i) {
            std::size_t sumSlot = memoryBlocks[i / blockSize];
            std::size_t sumOffset = i % blockSize;
            finalEmbedding[i] = gpu.readFromBlock(sumSlot, sumOffset) / count;
        }
    }
}
