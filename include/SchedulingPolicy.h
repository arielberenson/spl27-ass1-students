#ifndef SCHEDULING_POLICY_H_
#define SCHEDULING_POLICY_H_

#include <vector>
#include <cstddef>

class Request;
class GPU;

class SchedulingPolicy {
public:
    virtual ~SchedulingPolicy() = default;

    virtual std::vector<int> choose(
        const std::vector<const Request*>& eligible,
        const std::vector<GPU>& gpus
    ) const = 0;

    virtual SchedulingPolicy* clone() const = 0;
};

class ArrivalOrderPolicy : public SchedulingPolicy {
public:
    ~ArrivalOrderPolicy() override = default;

    std::vector<int> choose(
        const std::vector<const Request*>& eligible,
        const std::vector<GPU>& gpus
    ) const override;

    SchedulingPolicy* clone() const override;
};

class ShortestJobPolicy : public SchedulingPolicy {
public:
    std::vector<int> choose(
        const std::vector<const Request*>& eligible,
        const std::vector<GPU>& gpus
    ) const override;

    SchedulingPolicy* clone() const override;
};

class LongestPrefixPolicy : public SchedulingPolicy {
private:
    std::size_t getMaxCachedTokens(
        const Request* req,
        const std::vector<GPU>& gpus
    ) const;

public:
    std::vector<int> choose(
        const std::vector<const Request*>& eligible,
        const std::vector<GPU>& gpus
    ) const override;

    SchedulingPolicy* clone() const override;
};

#endif