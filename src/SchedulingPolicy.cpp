#include "SchedulingPolicy.h"
#include <vector>
#include <Request.h>
#include <algorithm>
#include "Request.h"
#include "GPU.h"
#include "Model.h"

std::vector<int> ArrivalOrderPolicy::choose(const std::vector<const Request*>& eligible, const std::vector<GPU>& gpus) const{
    std::vector<int> indices;

    for (std::size_t i = 0; i < eligible.size(); i++) {
        indices.push_back(i);
    }

    std::sort(indices.begin(), indices.end(),
        [&eligible](int a, int b) {

            const Request* r1 = eligible[a];
            const Request* r2 = eligible[b];

            if (r1->getAdmissionCycle() != r2->getAdmissionCycle()) {
                return r1->getAdmissionCycle() < r2->getAdmissionCycle();
            }

            return r1->getId() < r2->getId();
        }
    );

    return indices;
}

SchedulingPolicy* ArrivalOrderPolicy::clone() const {
    return new ArrivalOrderPolicy(*this);
}

std::size_t LongestPrefixPolicy::getMaxCachedTokens(const Request* req, const std::vector<GPU>& gpus) const {
    std::vector<std::string> cacheable = req->getCacheableTokens();
    if (cacheable.empty()) {
        return 0; //embedding requests have no cacheable tokens, so they will always return 0
    }

    std::size_t maxH = 0;
    for (const GPU& gpu : gpus) {
        PrefixMatch match = gpu.findLongestCachedPrefix(
            req->getModel().getId(),
            req->getModel().getEmbeddingSize(),
            cacheable
        );
        // ודא ב-GPU.h מה שם השדה המדויק של מספר המילים בתוך PrefixMatch
        if (match.matchedTokens > maxH) {
            maxH = match.matchedTokens;
        }
    }
    return maxH;
}

std::vector<int> LongestPrefixPolicy::choose(
    const std::vector<const Request*>& eligible,
    const std::vector<GPU>& gpus) const {

    std::vector<int> indices;
    for (std::size_t i = 0; i < eligible.size(); i++) {
        indices.push_back(i);
    }

    std::sort(indices.begin(), indices.end(),
        [this, &eligible, &gpus](int a, int b) {
            const Request* r1 = eligible[a];
            const Request* r2 = eligible[b];

            std::size_t h1 = getMaxCachedTokens(r1, gpus);
            std::size_t h2 = getMaxCachedTokens(r2, gpus);

            if (h1 != h2) {
                return h1 > h2;
            }

            return r1->getId() < r2->getId();
        }
    );

    return indices;
}

SchedulingPolicy* LongestPrefixPolicy::clone() const {
    return new LongestPrefixPolicy(*this);
}

std::vector<int> ShortestJobPolicy::choose(
    const std::vector<const Request*>& eligible,
    const std::vector<GPU>& gpus
) const {
    std::vector<int> indices;

    for (std::size_t i = 0; i < eligible.size(); i++) {
        indices.push_back(i);
    }

    std::sort(indices.begin(), indices.end(),
        [&eligible, &gpus](int a, int b) {

            const Request* reqA = eligible[a];
            const Request* reqB = eligible[b];

            std::size_t blocksA = gpus[0].getBlocksForMemory(
                reqA->getMaxNeededMemory()
            );

            std::size_t blocksB = gpus[0].getBlocksForMemory(
                reqB->getMaxNeededMemory()
            );

            if (blocksA != blocksB) {
                return blocksA < blocksB;
            }

            return reqA->getId() < reqB->getId();
        }
    );

    return indices;
}

SchedulingPolicy* ShortestJobPolicy::clone() const {
    return new ShortestJobPolicy(*this);
}

