#include "SharedNetwork.h"
#include <ctime>
#include <cmath>
#include <random>
#include <algorithm>
#include <cstdio>
#include <string>
#include <format>
#include <thread>
#include <cstring>
#include <unistd.h>
using namespace std;


#include "Network.h"
#include "DataManager.h"

using NeuronPointer = std::shared_ptr<Neuron>;
using EdgePointer = std::shared_ptr<Edge>;

void progress_bar(int current, int total, string message = "") {
    int barWidth = 50;
    float progress = (float)current / total;

    printf("\33[H");
    printf("["); 
    int pos = (int)(barWidth * progress);
    for (int i = 0; i < barWidth; ++i) {
        if (i < pos) printf("=");
        else if (i == pos) printf(">");
        else printf(" ");
    }
    if(message == ""){
        printf("] %f %%", (progress * 100));
    }else{
        printf("] %f%% %s ", (progress * 100), message.c_str());
    }
    fflush(stdout); // make sure it prints immediately
}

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

SharedNetwork::SharedNetwork() : data_manager(make_unique<DataManager>(this)){};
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
        for(auto& net : neuron->members) firval += net->hp.firing_value;
        neuron->value = (neuron->buf >= firval) ? 1 : 0; //maybe firing val is sum of firing vals from both networks?
        neuron->buf = 0.0;
    }
}

void SharedNetwork::clampData(){
    for(unique_ptr<DataTerminal>& terminal : data_manager->terminals){
        if(terminal->clamped){
            for(int i = 0; i < terminal->coordinates.size(); i++){
                terminal->coordinates[i]->value = terminal->values[i];
            }
        }
    }
}


void SharedNetwork::runDataset(int iterations, int train_window, int test_window, int null_window, int optimize_period , int verb, string out_file_name){
    //Verbose: 0- nothing 1- scores 2 - network 3- network + adj 4-hps

    vector<double> current_scores(data_manager->score_calculators.size(), 0.0);
    int score_steps = 0;

    string message;

    fstream fout;
    if(out_file_name != ""){
        fout.open(out_file_name);
        fout << "Iteration, score,\n";
    }
    for(int i = 0; i < iterations; i++){
	for(int t = 0; t < train_window + null_window + test_window; t++ ){
            message = "";
            if(verb >= 4){
                message.append(" HyperParameters (lr, reg, entropy_factor, decay, u_decay, det, firing_value, c_factor, alpha): \n");
                for(auto& net : sub_networks){
                    for(int p = 0; p < net->hp.size(); p++) message.append(format(" {:.3},", net->hp[p]));
                    message.append("\n");
                }
            }
            if(verb >= 3){
                message.append(" ADJ MATRICES: \n");
                for(auto& net : sub_networks) message.append(format(" {}|", net->adjString()));
            }if(verb >= 2){
            message.append("\n NETS: ");
            for(auto& net : sub_networks) message.append(format(" {}|", net->networkString()));
            }if(verb >= 1){
                message.append("\n SCORES: ");
                for(double score : current_scores) message.append(format(" {:} : " ,score/score_steps));
            }
            if (verb> 0) progress_bar(i, iterations, message);
            if(t == 0) for(unique_ptr<DataTerminal>& terminal : data_manager->terminals) terminal->clamped = true;
            if(t == train_window) for(unique_ptr<DataTerminal>& terminal : data_manager->terminals) terminal->clamped = false;
            if(t == train_window + null_window)  for(unique_ptr<DataTerminal>& terminal: data_manager->terminals) terminal->clamped = terminal->calibration; 

        	neuronFiring();
            clampData();

        	updateTrace();
            /*if(t < train_window)*/ for(auto& net : sub_networks) net->adj.updateAdj();

            if(t >= train_window + null_window){
                for(int s = 0; s < current_scores.size(); s++){
		              current_scores[s] += data_manager->score_calculators[s].score();
                      score_steps++;
                }
            }
        }

        if(i > 0 && i%optimize_period == 0){
            for(int s = 0; s < current_scores.size(); s++){
                for(auto& target : data_manager->score_calculators[s].targets){
                    target->opt.update(target->hp, current_scores[s]/score_steps); 
                    target->hp = target->opt.propose();
                }
            }
            current_scores = vector<double>(data_manager->score_calculators.size(), 0.0);
            score_steps = 0;
        }
        get<DataManager::Dataset>(data_manager->data_source).updateCurrentValues(data_manager.get());

        if(out_file_name != "") for(double score : current_scores) fout << i << "," << (score/((1+i%optimize_period)*test_window)) << "\n";
    }
    if(out_file_name != "") fout.close();
}
void SharedNetwork::runNethackOnline(int n_games = 300, int verb = 69){
    DataManager::NethackManager& nh = get<DataManager::NethackManager>(data_manager->data_source);
    nh.launchNetHack();
    int game = 0;
    string message;
    double score = -1.0;
    if(verb == 0) nh.watch = false;

    while (game <= n_games) {
        nh.step(data_manager.get());     
        this_thread::sleep_for(50ms);

        neuronFiring();
        clampData();
        updateTrace();
        for(auto& net : sub_networks) net->adj.updateAdj();
        
        nh.sendAction(data_manager.get());
        message = nh.buffer;
        nh.buffer.clear();
        if(verb >= 1){
            message.append("\n NETS: ");
            for(auto& net : sub_networks) message.append(format(" {}|", net->networkString()));
            message.append(format("\n GAME : {}", game));
            message.append(format("\n LAST SCORE: {}", score));
        }
        if(verb >= 2){
            message.append("\n HPS (lr, reg, entropy_factor, decay, u_decay, det, firing_value, c_factor, alpha):\n");
            for(auto& net : sub_networks){
                    for(int p = 0; p < net->hp.size(); p++) message.append(format("{:.3},", net->hp[p]));
                    message.append(" || ");
            }   
        }
        if(verb >= 3){
            message.append(" ADJ MATRICES: \n");
            for(auto& net : sub_networks) message.append(format(" {}|", net->adjString()));
        }

        if(verb > 0){ 
            write(STDOUT_FILENO, "\x1B[2J\x1B[H", 6);  // Clear screen and reset cursor
            write(STDOUT_FILENO, message.c_str(), message.length());
        }

        if (nh.checkDeath()) {
                score = nh.getScore();

            for (auto& target : sub_networks)
            {
                target->opt.update(target->hp, score);
                target->hp = target->opt.propose();
            }
            game++;
            nh.resetGame();
            this_thread::sleep_for(20ms);
        }
    }
}


void SharedNetwork::runPlayground(size_t iterations, size_t window, bool optimize, int verb){

    for(unique_ptr<DataTerminal>& terminal : data_manager->terminals) terminal->clamped = terminal->calibration;

    for(size_t i = 0; i < iterations; i++){
        get<DataManager::Playground>(data_manager->data_source).reset(data_manager.get());
        double av_reward = 0;
        for(size_t t = 0; t < window; t++){

            clampData();
            neuronFiring();
            clampData();

            get<DataManager::Playground>(data_manager->data_source).applySwitches(data_manager.get());
            updateTrace();
            
            double reward = get<DataManager::Playground>(data_manager->data_source).reward();
            for(auto& net : sub_networks) for(auto& neuron : net->neurons) neuron->reward = reward;
            for(auto& net : sub_networks) net->adj.updateAdj();
            av_reward += reward;


            string message = format("ITERATION {}/{} , reward {}|\n", i, iterations, reward);
            if(verb > 0){
                message.append("\nSWITCHES: ");
                for(DataManager::Playground::Switch s : get<DataManager::Playground>(data_manager->data_source).switches) message.append(format(" reward {}, flipped {} \n", s.reward , s.flipped ? "ON" : "OFF"));
            }
            if(verb >= 4){
                message.append(" HyperParameters (lr, reg, entropy_factor, decay, u_decay, det, firing_value, c_factor): \n");
                for(auto& net : sub_networks){
                    for(int p = 0; p < net->hp.size(); p++) message.append(format(" {:.3},", net->hp[p]));
                    message.append("\n");
                }
            }
            if(verb >= 3){
                message.append(" ADJ MATRICES: \n");
                for(auto& net : sub_networks) message.append(format(" {}|", net->adjString()));
            }if(verb >= 2){
                message.append("\n NETS: ");
                for(auto& net : sub_networks) message.append(format(" {}|", net->networkString()));
            }
           progress_bar(i*window + t, iterations*window, message);
        }
        if(optimize){
            av_reward /= window;
            for (auto& target : sub_networks)
            {
                target->opt.update(target->hp, 1.0 - 0.5*pow(1 - av_reward, 2.0));
                target->hp = target->opt.propose();
            }
        }
    }
}

void SharedNetwork::runLogicTest(size_t iterations, size_t window, size_t rest_time, vector<vector<vector<uint8_t>>> dataset, int optimize_period, string out_file_name){
    //dataset is [rule/transmitter][datapoint][bit]-shaped

    fstream fout;

    if(out_file_name != ""){
        fout.open(out_file_name);
        fout << "Iteration, score,\n";
    }

    for(size_t i = 0; i < iterations; i++){
        for(auto& rule : get<DataManager::LogicTest>(data_manager->data_source).rules) rule.transmitter->clamped = true;
        double reward_sum = 0;

        for(size_t d = 0; d < dataset.size(); d++){ 
            for(size_t t = 0; t < window; t++){
                string message = format("ITERATION {}/{} , reward {}|\n", i, iterations, reward_sum/((1+d)*(1+t)));
                message.append("\n NETS: ");
                for(auto& net : sub_networks) message.append(format(" {}|", net->networkString()));
                progress_bar(i*window + t, iterations*window, message);
                
                for(size_t r = 0; r < get<DataManager::LogicTest>(data_manager->data_source).rules.size(); r++) get<DataManager::LogicTest>(data_manager->data_source).rules[r].transmitter->values = dataset[r][d];
                clampData();
                neuronFiring();
                clampData();
                updateTrace();

                //per neuron reward so return a vector like {Nan, Nan, ..., reward_actual_value, Nan, ...} so the clamped neurons learn via reinforcement and the others rearrange
                
                //with playground for now it's all applied to the whole network so now let's try to uhm I am so bored
                for(auto& rule : get<DataManager::LogicTest>(data_manager->data_source).rules){ 
                    //WARNING: assuming each terminal is delegated to only one network so I'll just check the first neuron and the first network it belongs to
                    double reward = rule.logicScore(data_manager.get());
                    for(auto& neuron : rule.transmitter->coordinates[0]->members[0]->neurons) neuron->reward = reward; //I am in constant pain
                    for(auto& neuron : rule.receiver->coordinates[0]->members[0]->neurons) neuron->reward = reward; //Wa how did you guess that I'm not a professional programmer?
                    
                    reward_sum += reward/get<DataManager::LogicTest>(data_manager->data_source).rules.size();
                }
                for(auto& net : sub_networks) net->adj.updateAdj();
            
            }
            for(size_t rest = 0; rest < rest_time; rest++){
                for(auto& rule : get<DataManager::LogicTest>(data_manager->data_source).rules) rule.transmitter->clamped = false;
                neuronFiring();
                updateTrace();
            }
        }

        if(out_file_name != "")         fout << iterations << "," << reward_sum/((1+dataset.size())*(1+window)) <<"\n";


        if(i > 0 && i%optimize_period == 0){
            reward_sum /= window;
            for (auto& target : sub_networks)
            {
                target->opt.update(target->hp, 1.0 - 0.5*pow(1 - reward_sum/((1+dataset.size())*(1+window)), 2.0));
                target->hp = target->opt.propose();
            }
        }
    }

    if(out_file_name != "") fout.close();
}