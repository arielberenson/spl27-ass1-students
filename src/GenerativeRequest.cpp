#include "Request.h"
#include "Model.h"
#include "GPU.h"

GenerativeRequest::GenerativeRequest(int id, const Model& model, int admissionCycle, std::string prompt, std::string scriptedOutput,
    std::size_t maxOutputTokens)
    : Request(id, model, admissionCycle, prompt), scriptedOutput(scriptedOutput), maxOutputTokens(maxOutputTokens), tokenIndex(0) {
        outputTokens = model.tokenizer(scriptedOutput);
        if (outputTokens.size() > maxOutputTokens) {
            outputTokens.resize(maxOutputTokens);
        }
    }

std::size_t GenerativeRequest::getNeededMemory(const GPU& gpu) const{
    PrefixMatch match = gpu.findLongestCachedPrefix( 
        model.getId(),
        model.getEmbeddingSize(),
        tokens
    );
    std::size_t h = match.matchedTokens; // check exact field name on PrefixMatch in GPU.h
    int h;
    return (maxOutputTokens + tokens.size() - h) * model.getEmbeddingSize();
}

std::size_t GenerativeRequest::getMaxNeededMemory() const{
    return (maxOutputTokens + tokens.size()) * model.getEmbeddingSize();
}

std::vector<std::string> GenerativeRequest::getCacheableTokens() const{}

void GenerativeRequest::allocateOneBlock(GPU& gpu, std::size_t slot) const{
    gpu.addMemoryBlock(*this, slot);
}

Request* GenerativeRequest::clone(const Model& model) const{
    GenerativeRequest* copy = new GenerativeRequest(id, model, admissionCycle, "", scriptedOutput, maxOutputTokens);
    copy->tokens = tokens;
    copy->memoryBlocks = memoryBlocks;
    copy->reservedBlocks = reservedBlocks;
    copy->outputTokens = outputTokens;
    copy->maxOutputTokens = maxOutputTokens;
    copy->tokenIndex = tokenIndex;  
    return copy
}

bool GenerativeRequest::finished() const{
    return tokenIndex >= (tokens.size() + outputTokens.size());
}

std::string GenerativeRequest::getOutput() const {
    std::string result;
    for (std::size_t i = 0; i < outputTokens.size(); ++i) {
        result += outputTokens[i];
        if (i + 1 < outputTokens.size()) {
            result += " ";
        }
    }
    return result;
}

std::size_t GenerativeRequest::getNeedToUnreserve() const{
    return reservedBlocks; 
}

//void GenerativeRequest::reserveMemory(GPU& gpu){}

void GenerativeRequest::reserveMemory(GPU& gpu) {
    // 1. Find any full cached prefix blocks already on this GPU
    PrefixMatch match = gpu.findLongestCachedPrefix(
        model.getId(),
        model.getEmbeddingSize(),
        tokens
    );

    // 2. Acquire each cached block, record its slot, and skip its tokens
    for (std::size_t slot : match.slots) { // verify exact vector field name in PrefixMatch
        gpu.acquire(slot);
        memoryBlocks.push_back(slot);
    }
    nextTokenIndex = match.matchedTokens; // verify exact token count field name in PrefixMatch

    // 3. Reserve blocks for the remaining uncached prompt tokens + maxOutputTokens
    std::size_t blocksToReserve = gpu.getBlocksForMemory(getNeededMemory(gpu));
    gpu.reserve(blocksToReserve, *this);
    reservedBlocks = blocksToReserve;
}

//void GenerativeRequest::act(GPU& gpu){}

void GenerativeRequest::act(GPU& gpu) {
    if (finished()) {
        return;
    }

    std::size_t e = model.getEmbeddingSize();
    std::size_t blockSize = gpu.getBlockSize(); // verify exact getter name in GPU.h
    std::size_t tokensPerBlock = blockSize / e;

    // 1. Allocate a new block from our reservation if the current token starts a new block
    std::size_t blockIdx = nextTokenIndex / tokensPerBlock;
    if (blockIdx >= memoryBlocks.size()) {
        std::size_t newSlot = gpu.allocateBlock(*this);
        memoryBlocks.push_back(newSlot);
        reservedBlocks--; // keeps remaining reservation count in sync with GPU
    }

    // 2. Build the full sequence prefix [0 .. nextTokenIndex] (prompt tokens, then output tokens)
    std::vector<std::string> prefix;
    prefix.reserve(nextTokenIndex + 1);
    for (std::size_t i = 0; i <= nextTokenIndex; ++i) {
        if (i < tokens.size()) {
            prefix.push_back(tokens[i]);
        } else {
            prefix.push_back(outputTokens[i - tokens.size()]);
        }
    }

    // 3. Compute the KV vector for the current token and write it into the block
    std::size_t slot = memoryBlocks[blockIdx];
    std::size_t offset = (nextTokenIndex % tokensPerBlock) * e;
    model.generateTokenEmbedding(prefix, gpu, slot, offset);

    nextTokenIndex++;

    // 4. If this token just filled the block completely, register its prefix key in the cache
    if (nextTokenIndex % tokensPerBlock == 0) {
        gpu.assignPrefixToBlock(slot, prefix, model.getId());
    }
}

GenerativeRequest::~GenerativeRequest() = default;