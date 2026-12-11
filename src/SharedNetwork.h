#pragma once
#include <vector>
#include <memory>
#include <unordered_set>
#include <random>
#include <algorithm>
#include <cstdio>
#include <string>
#include <fstream>


#include "HyperParameters.h"
#include "HyperOptimizer.h"


struct Network;
struct Neuron;
struct Edge;
using NeuronPointer = std::shared_ptr<Neuron>;
using EdgePointer = std::shared_ptr<Edge>;


using namespace std;

struct SharedNetwork {
    vector<NeuronPointer> neurons;
    vector<EdgePointer> edges;
    vector<unique_ptr<Network>> sub_networks;

    SharedNetwork();
    ~SharedNetwork();

    NeuronPointer makeNeuron(uint8_t v, Network* n);
    EdgePointer makeEdge(const NeuronPointer& s, const NeuronPointer& d, double v);
    void makeSubNetwork(HyperParameters& hp);
    void mergeNeuron(NeuronPointer& dominant, NeuronPointer& recessive);
    void mergeNeuronsFromMatrix(vector<vector<int>> matrix, bool overlap);

    // Dynamics
    void updateTrace();
    void resetRandom();
    void neuronFiring();
    void clampData();
};
