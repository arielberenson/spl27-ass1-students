#include "Request.h"
#include "Model.h"
#include "GPU.h"

Request::Request(int id, const Model& model, int admissionCycle, std::string prompt)
    : id(id), model(model), admissionCycle(admissionCycle), 
    tokens(model.tokenizer(prompt)), memoryBlocks(),
     reservedBlocks(0){ }

int Request::getId() const {
    return id;
}

const Model& Request::getModel() const{
    return model;
}

int Request::getAdmissionCycle() const{
    return admissionCycle;
}

void Request::deallocateMemory(GPU& gpu){
    size_t remaining = getNeedToUnreserve();
    if (remaining > 0)
        gpu.unreserve(remaining, *this);
    for (size_t i : memoryBlocks)
        gpu.release(i);
    memoryBlocks.clear();
    reservedBlocks = 0;
}
