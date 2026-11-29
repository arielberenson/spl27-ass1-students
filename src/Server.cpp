#include <fstream>
#include <stdexcept>
#include "json.hpp"
#include "Server.h"
#include "SchedulingPolicy.h"
#include "Model.h"
#include <iostream>

using namespace std;
using json = nlohmann::json;

Server::Server(string configpath)
    : currCycle(0),
      gpus(),
      models(),
      nonSubmittedRequests(),
      waitingRequests(),
      activeRequests(),
      activeGpuIds(),
      policy(nullptr) {

    Config config = readConfig(configpath);

    if (config.policy == "arrivalOrder")
        policy = new ArrivalOrderPolicy();
    else if (config.policy == "shortestJob")
        policy = new ShortestJobPolicy();
    else
        policy = new LongestPrefixPolicy();

    for (const auto& gpuc : config.gpus){
        GPU gpu{
            gpuc.memoryBytes/config.blockSize,
            config.blockSize 
        };
        gpus.push_back(std::move(gpu));
    }
    for (const auto& modelc : config.models){
        Model* model = new Model{
            modelc.id, modelc.embeddingSize
        };
        models.push_back(model);
    }
    for (const RequestConfig& requestc : config.requests) {
        Model* model = findModel(requestc.modelId);
        Request* request = nullptr;
        if (requestc.type == RequestType::Generative){
            request = new GenerativeRequest(
                requestc.id,
                *model,
                requestc.admissionCycle,
                requestc.prompt,
                requestc.scriptedOutput,
                requestc.maxOutputTokens
            );
        } else {
            request = new EmbeddingRequest(
                requestc.id,
                *model,
                requestc.admissionCycle,
                requestc.prompt
            );
        }
        nonSubmittedRequests.push_back(request);
    }
}

Server::~Server() {
    for (Request* r : nonSubmittedRequests)
        delete r;
    for (Request* r : waitingRequests)
        delete r;
    for (Request* r : activeRequests)
        delete r;
    for (Model* m : models)
        delete m;
    delete policy;
}

Server::Server(const Server& other)
    : currCycle(other.currCycle),
      gpus(other.gpus),
      models(),
      nonSubmittedRequests(),
      waitingRequests(),
      activeRequests(),
      activeGpuIds(other.activeGpuIds),
      policy(nullptr) {
    
    for (Model* m : other.models)
        models.push_back(new Model(*m));
    for (Request* r : other.nonSubmittedRequests) {
        string modelId = r->getModel().getId();
        Request* copiedRequest = r->clone(*findModel(modelId));
        nonSubmittedRequests.push_back(copiedRequest);
    }
        for (Request* r : other.waitingRequests) {
        string modelId = r->getModel().getId();
        Request* copiedRequest = r->clone(*findModel(modelId));
        waitingRequests.push_back(copiedRequest);
    }
        for (Request* r : other.activeRequests) {
        string modelId = r->getModel().getId();
        Request* copiedRequest = r->clone(*findModel(modelId));
        activeRequests.push_back(copiedRequest);
    }
    if (other.policy != nullptr)
        policy = other.policy->clone();
}
Server& Server::operator=(const Server& other) {
    if (this != &other) {
        Server temp(other);
        *this = std::move(temp);
    }

    return *this;
}
Server::Server(Server&& other)
    : currCycle(other.currCycle),
      gpus(std::move(other.gpus)),
      models(std::move(other.models)),
      nonSubmittedRequests(std::move(other.nonSubmittedRequests)),
      waitingRequests(std::move(other.waitingRequests)),
      activeRequests(std::move(other.activeRequests)),
      activeGpuIds(std::move(other.activeGpuIds)),
      policy(other.policy) {

    other.currCycle = 0;
    other.policy = nullptr;

    other.gpus.clear();
    other.models.clear();
    other.nonSubmittedRequests.clear();
    other.waitingRequests.clear();
    other.activeRequests.clear();
    other.activeGpuIds.clear();
}
Server& Server::operator=(Server&& other){
    if (this != &other) {
        for (Request* r : nonSubmittedRequests)
            delete r;
        for (Request* r : waitingRequests)
            delete r;
        for (Request* r : activeRequests)
            delete r;
        for (Model* m : models)
            delete m;

        delete policy;
        currCycle = other.currCycle;
        gpus = std::move(other.gpus);
        models = std::move(other.models);
        nonSubmittedRequests = std::move(other.nonSubmittedRequests);
        waitingRequests = std::move(other.waitingRequests);
        activeRequests = std::move(other.activeRequests);
        activeGpuIds = std::move(other.activeGpuIds);
        policy = other.policy;

        other.currCycle = 0;
        other.policy = nullptr;
        other.gpus.clear();
        other.models.clear();
        other.nonSubmittedRequests.clear();
        other.waitingRequests.clear();
        other.activeRequests.clear();
        other.activeGpuIds.clear();
    }

    return *this;
}
void Server::serve() {
    while (step()) {
    }

    size_t totalCacheHits = 0;
    size_t totalEvictions = 0;

    for (const GPU& gpu : gpus) {
        totalCacheHits += gpu.getCacheHits();
        totalEvictions += gpu.getEvictions();
    }

    cout << "summary: cycles=" << currCycle << " cache_hits="
    << totalCacheHits << " evictions=" << totalEvictions << endl;
}

bool Server::step() {
    if (nonSubmittedRequests.empty() &&
        waitingRequests.empty() &&
        activeRequests.empty()) {
        return false;
    }

    size_t i = 0;

    while (i < nonSubmittedRequests.size()) {
        
        Request* request = nonSubmittedRequests[i];

        
        if (request->getAdmissionCycle() == currCycle) {
            if (canEverFit(request)) {
                waitingRequests.push_back(request);
            } else {
                cout << "rejected " << request->getId()
                << " cycle=" << currCycle << endl;
                delete request;
            }
            nonSubmittedRequests.erase(
                nonSubmittedRequests.begin() + i
            );
        }
        else {
            i++;
        }
    }
    vector<const Request*> eligible(
        waitingRequests.begin(),
        waitingRequests.end()
    );

    vector<int> order = policy->choose(eligible, gpus);
    vector<bool> toAdmit(waitingRequests.size(), false);
    for (int index : order) {
        Request* req = waitingRequests[index];
        if(admitRequest(req))
            toAdmit[index] = true;
    }
    for (size_t i = waitingRequests.size(); i > 0; --i) {
        if (toAdmit[i - 1]) {
            waitingRequests.erase(waitingRequests.begin() + (i - 1));
        }
    }

    size_t j = 0;

    while (j < activeRequests.size()) {
        Request* request = activeRequests[j];
        GPU& gpu = gpus[activeGpuIds[j]];

        request->act(gpu);

        if (request->finished()) {
            // Print output
            cout << "finished " << request->getId() << " cycle=" 
            << currCycle << " gpu=" << activeGpuIds[j] << ": " << 
            request->getOutput() << endl;
            request->deallocateMemory(gpu);
            delete request;
            activeRequests.erase(activeRequests.begin() + j);
            activeGpuIds.erase(activeGpuIds.begin() + j);
        }
        else {
            j++;
        }
    }

    currCycle++;
    return true;
}

bool Server::admitRequest(Request* request) {

    int chosenGpuId = -1;
    size_t chosenPrefixLength = 0;
    size_t chosenNeededBlocks = 0;
    int bestGpuPrefixLengthId = -1;
    size_t bestPrefixLength = 0;
    vector<size_t> bestPrefixBlocks;

    for (size_t i = 0; i < gpus.size(); i++) {
        GPU& gpu = gpus[i];

        size_t newBlocks = gpu.getBlocksForMemory(
            request->getNeededMemory(gpu)
        );

        PrefixMatch prefix = gpu.findLongestCachedPrefix(
            request->getModel().getId(),
            request->getModel().getEmbeddingSize(),
            request->getCacheableTokens()
        );
        
        size_t idleBlocks = 0;

        for (size_t slot : prefix.blockIds) {
            if (gpu.isIdle(slot))
                idleBlocks++;
        }
        size_t neededBlocks = newBlocks + idleBlocks;

        size_t prefixLength = prefix.blockIds.size();

        if (prefixLength > bestPrefixLength){
            bestGpuPrefixLengthId = i;
            bestPrefixLength = prefixLength;
            bestPrefixBlocks = prefix.blockIds;
        }

        if (neededBlocks > gpu.availableSlots())
            continue;

        if (chosenGpuId == -1 ||
            prefixLength > chosenPrefixLength ||
            (prefixLength == chosenPrefixLength && neededBlocks < chosenNeededBlocks)) {

            chosenGpuId = i;
            chosenPrefixLength = prefixLength;
            chosenNeededBlocks = neededBlocks;
        }

    }
    if (chosenGpuId == -1)
        return false;

    if (bestPrefixLength > chosenPrefixLength) {
        gpus[chosenGpuId].copyMemoryFromOtherGPU(
            gpus[bestGpuPrefixLengthId],
            bestPrefixBlocks);
    }
    request->reserveMemory(gpus[chosenGpuId]);
    activeRequests.push_back(request);
    activeGpuIds.push_back(chosenGpuId);
    return true;
}

bool Server::canEverFit(const Request* request) const {
    for (const GPU& gpu : gpus) {
        size_t needed = gpu.getBlocksForMemory(
            request->getMaxNeededMemory()
        );

        if (needed <= gpu.getBlocksNum()) {
            return true;
        }
    }

    return false;
}
Config Server::readConfig(string configPath) const{
    std::ifstream input(configPath);
    json config;
    input >> config;
    // All the GPUs have the same block size.
    size_t blockSize = config["block_size"].get<size_t>();
    vector<GPUConfig> gpuConfigs;
    for(auto& gpu: config["gpus"]){
        size_t memoryBytes = gpu["memory_bytes"].get<size_t>();
        GPUConfig gpuConfig{memoryBytes};
        gpuConfigs.push_back(gpuConfig);
    }
    vector<ModelConfig> modelConfigs;
    for(auto& model: config["models"]){
        string id = model["id"].get<string>();
        size_t embeddingSize = model["embedding_size"].get<size_t>();
        ModelConfig modelConfig{id, embeddingSize};
        modelConfigs.push_back(modelConfig);
    }
    vector<RequestConfig> requestConfigs;
    for(auto& request: config["requests"]){
        size_t id = request["id"].get<size_t>();
        string typeStr = request["type"].get<string>();
        if(typeStr != "generative" && typeStr != "text_embedder"){
            throw invalid_argument("invalid request type");
        }
        RequestType type = typeStr=="generative"?RequestType::Generative:RequestType::TextEmbedder;
        string modelId = request["model"].get<string>();
        int admissionCycle = request["cycle"].get<int>();
        string prompt = request["prompt"].get<string>();
        string scriptedOutput = "";
        if (request.count("scripted_output") > 0) {
            scriptedOutput = request["scripted_output"].get<string>();
        }
        size_t maxOutputTokens = 0;
        if (request.count("max_output_tokens") > 0) {
            maxOutputTokens = request["max_output_tokens"].get<size_t>();
        }
        RequestConfig reqConfig{id, type, modelId, admissionCycle, prompt, scriptedOutput, maxOutputTokens};
        requestConfigs.push_back(reqConfig);
    }

    if (config.count("scheduling_policy") == 0) {
        throw invalid_argument("missing scheduling policy");
    }
    string policy = config["scheduling_policy"].get<string>();

    return Config{blockSize, gpuConfigs, modelConfigs, requestConfigs, policy};
}

Model* Server::findModel(const std::string& modelId) const {
    for (Model* model : models) {
        if (model->getId() == modelId)
            return model;
    }

    throw std::invalid_argument("Model not found");
}