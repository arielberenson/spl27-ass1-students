#include "Request.h"
#include "Model.h"
#include "GPU.h"

EmbeddingRequest::EmbeddingRequest(int id, const Model& model, int admissionCycle, std::string prompt)
    : Request(id, model, admissionCycle, prompt), tokenIndex(0), finalEmbedding() {}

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
    return reservedBlocks; //every time we reserve blocks we allocate them right away and in the same function, and set reserved blocks back to 0, so it always should return 0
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
    //like we pointed out in the comment of getNeedToUnreserve, we allocate all the blocks we reserved right away, and set reservedBlocks back to 0
}


void EmbeddingRequest::act(GPU& gpu) {
    if (finished()) {
        return;
    }
    std::size_t embeddingSize = model.getEmbeddingSize();
    std::size_t blockSize = gpu.getBlockSize();

    // 1. Generate the vector for the SINGLE current token into the scratch region (logical offset e)

    std::vector<std::string> currentToken = {tokens[tokenIndex]};
    std::size_t scratchSlot = memoryBlocks[embeddingSize / blockSize]; //we need 2 * embedding size worth of int slots in the GPU memory, and this is where the seocnd half starts, and it is called the scratch area
    std::size_t scratchOffset = embeddingSize % blockSize;
    model.generateTokenEmbedding(currentToken, gpu, scratchSlot, scratchOffset); //the model computes the (embedding size) integers for the token and writes them into the cpu at the scartch area
    
    // 2. Add each of the (embeddingSize) integers from the scratch area into the running sum 
    //each vector that represents a word is of size embeddingSize, and the sum vector is also of size embeddingSize, and we add them element by element
    for (std::size_t i = 0; i < embeddingSize; ++i) {
        std::size_t sumSlot = memoryBlocks[i / blockSize]; //finds exactly where the i'th element lives
        std::size_t sumOffset = i % blockSize;

        int currentSum = gpu.readFromBlock(sumSlot, sumOffset); //reads from the GPU memory the current value of the sum vector at index i
        int tokenVal = gpu.readFromBlock(scratchSlot, scratchOffset + i);
        gpu.writeToBlock(sumSlot, sumOffset, currentSum + tokenVal);
    }
    tokenIndex++;

    // 3. If that was the last token, compute and save the mean vector for getOutput()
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

EnbeddingRequest::~EmbeddingRequest() = default;