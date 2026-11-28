#include "GPU.h"
#include "MemoryBlock.h"
#include "Request.h"

GPU::GPU(std::size_t blocksNum, std::size_t blockSize)
    : blocksNum(blocksNum),
      blockSize(blockSize),
      memory(blocksNum, nullptr) {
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

void GPU::acquire(std::size_t slot){
    //memory
}
