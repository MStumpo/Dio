#include "SharedNetwork.h"
#include <ctime>
#include <cmath>
#include <random>
#include <algorithm>
#include <cstdio>
#include <string>

#include <cstring>
#include <unistd.h>
using namespace std;

#include "SharedNetwork.h"
#include "Network.h"

using NeuronPointer = std::shared_ptr<Neuron>;
using EdgePointer = std::shared_ptr<Edge>;

// ---------------- Neuron / Edge creation ----------------
NeuronPointer SharedNetwork::makeNeuron(uint8_t v, Network* n) {
    auto p = make_shared<Neuron>(v, 0.0, n);
    neurons.push_back(p);
    return p;
}

EdgePointer SharedNetwork::makeEdge(const NeuronPointer& s, const NeuronPointer& d, double v) {
    auto p = make_shared<Edge>(s, d, v);
    edges.push_back(p);
    return p;
}

SharedNetwork::SharedNetwork() = default;
SharedNetwork::~SharedNetwork() = default;

// ---------------- Merge neurons ---------------- IN THIS CASE edges aren't removed from AdjMatrix because I still want both networks to be able to modify the merged neuron
void SharedNetwork::mergeNeuron(NeuronPointer& dominant, NeuronPointer& recessive) {

    if (dominant.get() == recessive.get()) return; //if you merge a neuron with itself it'll then get deleted and this whole thing breaks and that's what they call a no bueno in China

    unordered_set<Network*> seen(dominant->members.begin(), dominant->members.end());
    for (auto* ptr : recessive->members) {
        if (seen.insert(ptr).second) {
            dominant->members.push_back(ptr);
        }
    }

    edges.erase(
        remove_if(edges.begin(), edges.end(), [&](auto& e) {
            return (e->sender == dominant && e->destination == recessive || e->sender == recessive && e->destination == dominant);
        }),
        edges.end()
    );

    for (auto& e : edges) {
        if (e->sender == recessive) e->sender = dominant;
        if (e->destination == recessive) e->destination = dominant;
    }
    
    // Remove recessive neuron from list
    neurons.erase(remove(neurons.begin(), neurons.end(), recessive), neurons.end());
    
    // Update reference
    recessive = dominant;
}


void SharedNetwork::mergeNeuronsFromMatrix(vector<vector<int>> matrix, bool overlap = false){ //i->j means network i merges matrix[i] neurons with network j (i dominant)
    //Also rule of thumb: merged neurons get assigned back to front, terminals are assigned front to back (although terminals can bind to merged neurons, but it's probably not a good idea)
    vector<int> buffer(matrix.size(), 0);
    for(int r = 0; r < matrix.size(); r++) for(int c = 0; c < matrix[r].size(); c++) if(r != c && matrix[r][c] > 0){

        for(int i = 0; i < matrix[r][c]; i++){
            size_t idx_r = sub_networks[r]->hp.NEURON_SIZE-1 - buffer[r] - i;
            size_t idx_c = sub_networks[c]->hp.NEURON_SIZE-1 - buffer[c] -i;
            mergeNeuron(sub_networks[r]->neurons[idx_r], sub_networks[c]->neurons[idx_c]);
        }
        if(!overlap){
            buffer[r] += matrix[r][c];
            buffer[c] += matrix[r][c];
        }
    }
}

void SharedNetwork::makeSubNetwork(HyperParameters& hp){

    sub_networks.push_back(std::make_unique<Network>(this, hp));

}

// ---------------- Dynamics ---------------- Sender neuron's original net controls trace decay
void SharedNetwork::updateTrace() {

    for (auto& n : neurons) {
        //n->trace = n->trace * n->members[0]->hp.decay + (1 - exp(-n->members[0]->hp.decay)) * n->value;
        n->trace = n->trace * (1-n->members[0]->hp.decay) + n->value*(1-n->trace)*n->members[0]->hp.decay;
    } 
    for (auto& e : edges) {
        //e->U = e->U * e->sender->members[0]->hp.u_decay +
        //       (1 - exp(-e->sender->members[0]->hp.u_decay)) * e->sender->trace * 2 * (e->destination->value - 0.5);
        e->U = e->U * (1-e->sender->members[0]->hp.u_decay) +
               e->sender->members[0]->hp.u_decay*(1 - abs(e->U)) * e->sender->trace * 2 * (e->destination->value - 0.5);
    }
}
void SharedNetwork::resetRandom(){
    mt19937 gen(random_device{}());
    uniform_real_distribution<double> unif(-1.0, 1.0);
    for(auto& e : edges){
        e->value = unif(gen);
        e->destination->value = false;
        e->sender->value = false;
    }
}

void SharedNetwork::neuronFiring() {
    mt19937 gen(random_device{}());
    uniform_real_distribution<double> unif(0.0, 1.0);

    for (auto& e : edges) {
        if (e->sender->value) {
            e->destination->buf += (unif(gen) < e->value)
                                  ? (e->value > 0 ? 1 : -1)
                                  : e->sender->members[0]->hp.determinism * e->value;
        }
    }

    for (auto& neuron : neurons) {
        double firval = 0;
        for(auto& net : neuron->members) firval += net->hp.firing_value; //TODO check if this is good
        neuron->value = (neuron->buf >= firval) ? 1 : 0; //maybe firing val is sum of firing vals from both networks?
        neuron->buf = 0.0;
    }
}

