#include "Request.h"
#include "Model.h"
#include "GPU.h"

GenerativeRequest::GenerativeRequest(
    int id,
    const Model& model,
    int admissionCycle,
    std::string prompt,
    std::string scriptedOutput,
    std::size_t maxOutputTokens
)
    : Request(id, model, admissionCycle, prompt),
      scriptedOutput(scriptedOutput),
      outputTokens(model.tokenizer(scriptedOutput)),
      tokenIndex(0),
      maxOutputTokens(maxOutputTokens) {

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
    std::size_t h = match.matchedTokens;
    return (maxOutputTokens + tokens.size() - h) * model.getEmbeddingSize();
}

std::size_t GenerativeRequest::getMaxNeededMemory() const{
    return (maxOutputTokens + tokens.size()) * model.getEmbeddingSize();
}

std::vector<std::string> GenerativeRequest::getCacheableTokens() const{
    return tokens;
}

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
    return copy;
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



void GenerativeRequest::reserveMemory(GPU& gpu) {
    
    PrefixMatch match = gpu.findLongestCachedPrefix(
        model.getId(),
        model.getEmbeddingSize(),
        tokens
    );

    
    for (std::size_t slot : match.blockIds) {
        gpu.acquire(slot);
        memoryBlocks.push_back(slot);
    }
    tokenIndex = match.matchedTokens; 

    
    std::size_t blocksToReserve = gpu.getBlocksForMemory(getNeededMemory(gpu));
    gpu.reserve(blocksToReserve, *this);
    reservedBlocks = blocksToReserve;
}

void GenerativeRequest::act(GPU& gpu) {
    if (finished()) {
        return;
    }

    std::size_t e = model.getEmbeddingSize();
    std::size_t blockSize = gpu.getBlockSize(); 
    std::size_t tokensPerBlock = blockSize / e;

    
    std::size_t blockIdx = tokenIndex / tokensPerBlock;
    if (blockIdx >= memoryBlocks.size()) {
        std::size_t newSlot = gpu.allocateBlock(*this);
        memoryBlocks.push_back(newSlot);
        reservedBlocks--; 
    }

    std::vector<std::string> prefix;
    prefix.reserve(tokenIndex + 1);
    for (std::size_t i = 0; i <= tokenIndex; ++i) {
        if (i < tokens.size()) {
            prefix.push_back(tokens[i]);
        } else {
            prefix.push_back(outputTokens[i - tokens.size()]);
        }
    }

    
    std::size_t slot = memoryBlocks[blockIdx];
    std::size_t offset = (tokenIndex % tokensPerBlock) * e;
    model.generateTokenEmbedding(prefix, gpu, slot, offset);

    tokenIndex++;

    
    if (tokenIndex % tokensPerBlock == 0) {
        gpu.assignPrefixToBlock(slot, prefix, model.getId());
    }
}
