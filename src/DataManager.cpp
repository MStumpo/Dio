#include <vector>
#include <random>
#include <cmath>
#include <algorithm>
#include <fstream>
#include <sstream>
#include <string>
#include <regex>

#include <pty.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <sys/wait.h>

#include <format>
#include <thread>

#include "SharedNetwork.h"
#include "DataManager.h"

using namespace std;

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


DataManager::DataManager(SharedNetwork* net) : shared_network(net){}

DataManager::Dataset::Dataset(DataManager* manager, string p){

    ifstream file(p);
    //Csv rules: while in same sub_net, see if data_id is always increasing, if data_id resets to 0 in the same sub_net then assign a new Terminal
    //THIS ALGO DOES NOT REMEMBER PREV_SUB_NET_NEURONS FROM PREVIOUSLY ACCESSED NETS SO PLEASE WRITE DATASETS SEQUENTIALLY TO AVOID OVERRIDES
    string line;
    int prev_sub_net_neuron = 0;
    int prev_sub_net = 0;
    while(getline(file, line)){
        stringstream ss(line);
        string sub_net;
        string data_id;
        string shuff;
        string values_string;
        vector<uint8_t> values;

        getline(ss, sub_net, ',');
        getline(ss, data_id, ',');
        getline(ss, shuff, ',');
        getline(ss, values_string, ',');

        if(sub_net == "sub_net") continue;

        for(char c : values_string) values.push_back(c == '1' ? true : false);

        if(stoi(data_id) == 0){
            manager->createNewTerminal(manager->terminals.size(), values.size(), false);

            dataset.push_back(vector<vector<uint8_t>>({}));
            shuffle.push_back((shuff == "1" ? 1 : 0));

            if(stoi(sub_net) != prev_sub_net) prev_sub_net_neuron = 0;

            for(int i = 0; i < values.size(); i++) manager->terminals[manager->terminals.size()-1]->coordinates.push_back(manager->shared_network->sub_networks[stoi(sub_net)]->neurons[prev_sub_net_neuron + i]);

            prev_sub_net_neuron += values.size();
            prev_sub_net = stoi(sub_net);
        }
        dataset[dataset.size()-1].push_back(values); //always update to latest terminal dataset is read [TERMINALID][DATA_INDEX][BIT]
    }
}

void DataManager::createNewTerminal(int id, size_t size, bool calibration=false){
    terminals.push_back(make_unique<DataTerminal>(id, size, calibration));
}

void DataManager::bindTerminalNeurons(size_t terminal_index, size_t network_index, vector<size_t> neuron_indexes, vector<bool> calibration){
    for(size_t idx : neuron_indexes){
        terminals[terminal_index]->coordinates.push_back(shared_network->sub_networks[network_index]->neurons[idx]);
    }
}

void DataManager::createScoreRule(vector<int> ids, vector<double> weights, vector<int> eval_ids){
    vector<DataTerminal*> targets;
    vector<Network*> eval_targets;
    for(int id : ids){
        for(unique_ptr<DataTerminal>& t : terminals){
            if(t->id == id) targets.push_back(t.get()); //this condition is redundant if ID is equal to index but oh well
        }
    }
    for(int id : eval_ids){
        eval_targets.push_back(shared_network->sub_networks[id].get()); //for some reason this works but &shared_network->sub_net[id] doesn't
    }
    score_calculators.push_back(ScoreCalculator(targets, weights, eval_targets));
}

void DataManager::Dataset::updateCurrentValues(DataManager* manager){
    int rand_idx = rand()%dataset[0].size(); //we need to assume all terminals have the same number of indices  
    for(int i = 0; i < dataset.size(); i++){//[terminal ID][data index][bit]
        if(!shuffle[i]){ manager->terminals[i]->updateValues(dataset[i][(current_iteration+1)%dataset[i].size()]);}
        else {
            manager->terminals[i]->updateValues(dataset[i][rand_idx]);
        }
    }
    current_iteration++;
}

double DataManager::ScoreCalculator::score(){
    double final_score = 0.0;
    double final_weights = 0.0;
    for(int i = 0; i < terminal_ptrs.size(); i++){
        if(!terminal_ptrs[i]->clamped && weights[i] != 0.0){
            for(int j = 0; j < terminal_ptrs[i]->size; j++) final_score += weights[i]*(terminal_ptrs[i]->coordinates[j]->value == terminal_ptrs[i]->values[j] ? 1.0 : -1.0)/((double) terminal_ptrs[i]->size);
	    final_weights += weights[i];
        }
    }
    return final_score/(final_weights);
}

DataManager::NethackManager::NethackManager(
    DataManager* manager,
    vector<int> input_indexes,
    int output_index
)
    : input_nets(input_indexes),
      output_net(output_index),
      master_fd(-1),
      nh_pid(-1)
{
    screen_bits.resize(N * BITS_PER_CELL, 0);


    //These distribute the screen bits throughout the input nets as equally as possible so it's not gonna be plugged in createNewTerminal
    for (int i = 0; i < input_nets.size(); i++) {
        manager->terminals.push_back(make_unique<DataTerminal>(
            input_nets[i],
            (screen_bits.size() / input_nets.size()) +
                (i == 0) * screen_bits.size() % input_nets.size(),
            false
        ));

        for (int n = 0;
             n < (screen_bits.size() / input_nets.size()) +
                     (i == 0) * screen_bits.size() % input_nets.size();
             n++) {

            manager->terminals.back()->coordinates.push_back(
                manager->shared_network->sub_networks[input_nets[i]]->neurons[n]
            );
            manager->terminals.back()->clamped = true;
        }
    }

    manager->terminals.push_back(make_unique<DataTerminal>(
        output_net,
        BITS_PER_ACTION,
        false
    ));

    for (int n = 0; n < BITS_PER_ACTION; n++) {
        manager->terminals.back()->coordinates.push_back(
            manager->shared_network
                ->sub_networks[output_index]
                ->neurons[
                    manager->shared_network
                        ->sub_networks[output_index]
                        ->hp.NEURON_SIZE - 1 - n
                ]
        );
    }

    manager->terminals.back()->clamped = false;
}

string stripAnsi(const string& input) {
    static const regex ansi("\x1B\\[[0-9;]*[A-Za-z]");
    return regex_replace(input, ansi, " ");
}

void DataManager::NethackManager::launchNetHack() {
    fflush(nullptr);
    setenv("TERM", "xterm", 1);

    nh_pid = forkpty(&master_fd, nullptr, nullptr, nullptr);
    if (nh_pid < 0) {
        write(
            2,
            "the child failed\n",
            sizeof("the child failed\n") - 1
        );
        perror("forkpty failed");
        _exit(1);
    }

    if (nh_pid == 0) {
        write(2, "child alive\n", sizeof("child alive\n") - 1);
        execl("/usr/bin/nethack", "nethack", nullptr);
        _exit(1);
    }
    fcntl(master_fd, F_SETFL, O_NONBLOCK);


    write(master_fd, "y", 1);
    write(master_fd, "\n", 1);
}

void DataManager::NethackManager::resetGame() {
    if (master_fd >= 0) {
        close(master_fd);
        master_fd = -1;
    }

    if (nh_pid > 0) {
        int status;
        while (waitpid(nh_pid, &status, 0) == -1 && errno == EINTR) {}
        nh_pid = -1;
    }

    fill(screen_bits.begin(), screen_bits.end(), 0);
    turn_count = 0;
    timeout = 0;
    buffer.clear();  
    launchNetHack();
}

void DataManager::NethackManager::readScreen() {
    char tmp[4096*2];
    ssize_t n;
    while ((n = read(master_fd, tmp, sizeof(tmp))) > 0) {
        buffer.append(tmp, n);
    }
}

void DataManager::NethackManager::step(DataManager* manager) {

    readScreen();

    vector<uint8_t> prev_bits = screen_bits;

    parseScreen();

    if(prev_bits == screen_bits){
        write(master_fd, " ", 1);
        write(master_fd, ".", 1);
        write(master_fd, "\n", 1);
        timeout++;
    }else{
        timeout = 0;
        turn_count++;
        for (int i = 0; i < input_nets.size(); i++) {
            manager->terminals[i]->updateValues(
                vector<uint8_t>(
                    screen_bits.begin() + manager->terminals[i]->size * i,
                    screen_bits.begin() + manager->terminals[i]->size * (i + 1)
                )
            );
        }
    }   
}

bool DataManager::NethackManager::checkDeath() {
    if ((buffer.find("REST") != string::npos
        && buffer.find("PEACE") != string::npos) || timeout >= TIMEOUTMAX) {
        return true;
    }
    return false;
}

void DataManager::NethackManager::parseScreen() {
    fill(screen_bits.begin(), screen_bits.end(), 0); 
    //this just reads the first N visible characters in the buffer and passes them to the screen bits
    int idx = 0;
    vector<uint8_t> current_cell(BITS_PER_CELL, 0);
    for(int i = buffer.size()-1; i >= 0 && idx < N*BITS_PER_CELL; i--){ //read it backwards to be compatible with a non-clearing buffer
        if(buffer[i] == ' ') continue;

        for(int a = 0; a < visible_cells.size(); a++){
            if(buffer[i] == visible_cells[a]){
                generate(current_cell.rbegin(), current_cell.rend(), [n = a % (1 << BITS_PER_CELL)]() mutable { auto b = n & 1; n >>= 1; return b; });
                //People are using LLMs for all the wrong reasons like look at this shit this is a oneliner for binary(a%BITSPERCELL) 
                for(int b = 0; b < BITS_PER_CELL; b++){
                    screen_bits[idx] = current_cell[b];
                    idx++;
                }
                break;
            }
        }
    }
}

double DataManager::NethackManager::getScore() {
    regex r(R"((\d+)\s*Au)");
    smatch m;
    regex_search(buffer, m, r);
    double score = (m.size() >= 1) ? stod(m[1]) : -1;

    return (score + 1)/(score + K/turn_count) ;
}

void DataManager::NethackManager::sendAction(DataManager* manager) {
    int code = 0;

    for (int b = 0; b < BITS_PER_ACTION; b++) {
        code |= manager->terminals.back()->coordinates[b]->value << b;
    }

    int action_idx = code % actions.size();
    char action = actions[action_idx];

    write(master_fd, &action, 1);
}

double DataManager::Playground::reward(){
    double final_reward = 0;
    for(Switch& s : switches) if(s.flipped) final_reward += s.reward;

    return final_reward;
}

void DataManager::Playground::applySwitches(DataManager* manager){
    for(Switch& s : switches){
        if(s.clamper && s.transmitter->clamped) continue;
        for(vector<uint8_t> vals : s.triggers){
            bool activated = true;
            for(int b = 0; b < s.transmitter->size; b++)if(s.transmitter->coordinates[b]->value != vals[b]){
                activated = false;
                break;
            }
            if(activated){
                s.flipped = true;
                if(s.clamper) s.transmitter->clamped = true;
                break;
            }else{
                s.flipped = false;
            }
        }
    }
}

void DataManager::Playground::reset(DataManager* manager){
    for(Switch& s : switches){
        s.transmitter->clamped = false;
        s.flipped = false;
    } 
}

DataManager::Playground::Playground(){
    switches = {};
}

void DataManager::makeDatasetManager(string p){
    data_source.emplace<Dataset>(this, p);
}
void DataManager::makeNethackManager(vector<int> input_indexes, int output_index){
    data_source.emplace<NethackManager>(this, input_indexes, output_index);
}
void DataManager::makePlayground(){
    data_source.emplace<Playground>();
}
void DataManager::makeLogicTest(){
    data_source.emplace<LogicTest>();
}

double DataManager::LogicTest::LogicRule::logicScore(DataManager* manager){
    double score = 0.0;
    uint8_t result = 0;
    bool first = true;

    for (uint8_t bit : transmitter->values)
        switch (operation) {
        case 0: // identity (just pass through last value or collect)
            result = bit;
            break;

        case 1: // NOT (bitwise invert each bit)
            result = !bit;
            break;

        case 2: // AND
            if (first) {
                result = bit;
                first = false;
            } else {
                result &= bit;
            }
            break;

        case 3: // OR
            if (first) {
                result = bit;
                first = false;
            } else {
                result |= bit;
            }
            break;

        case 4: // XOR
            if (first) {
                result = bit;
                first = false;
            } else {
                result ^= bit;
            }
            break;
        default:
            // invalid operation
            break;
    }

    for(size_t b = 0; b < receiver->coordinates.size(); b++) score += (receiver->coordinates[b]->value == result ? 1.0/receiver->values.size() : -1.0)/receiver->values.size();


    return score;
}


void DataManager::clampData(){
    for(unique_ptr<DataTerminal>& terminal : terminals){
        if(terminal->clamped){
            for(int i = 0; i < terminal->coordinates.size(); i++){
                terminal->coordinates[i]->value = terminal->values[i];
            }
        }
    }
}


void DataManager::runDataset(int iterations, int train_window, int test_window, int null_window, int optimize_period , int verb, string out_file_name){
    //Verbose: 0- nothing 1- scores 2 - network 3- network + adj 4-hps

    vector<double> current_scores(score_calculators.size(), 0.0);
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
                for(auto& net : shared_network->sub_networks){
                    for(int p = 0; p < net->hp.size(); p++) message.append(format(" {:.3},", net->hp[p]));
                    message.append("\n");
                }
            }
            if(verb >= 3){
                message.append(" ADJ MATRICES: \n");
                for(auto& net : shared_network->sub_networks) message.append(format(" {}|", net->adjString()));
            }if(verb >= 2){
            message.append("\n NETS: ");
            for(auto& net : shared_network->sub_networks) message.append(format(" {}|", net->networkString()));
            }if(verb >= 1){
                message.append("\n SCORES: ");
                for(double score : current_scores) message.append(format(" {:} : " ,score/score_steps));
            }
            if (verb> 0) progress_bar(i, iterations, message);
            if(t == 0) for(unique_ptr<DataTerminal>& terminal : terminals) terminal->clamped = true;
            if(t == train_window) for(unique_ptr<DataTerminal>& terminal : terminals) terminal->clamped = false;
            if(t == train_window + null_window)  for(unique_ptr<DataTerminal>& terminal: terminals) terminal->clamped = terminal->calibration; 

            clampData();
            shared_network->neuronFiring();
            clampData();

            shared_network->updateTrace();
            for(auto& net : shared_network->sub_networks) net->adj.updateAdj();

            if(t >= train_window + null_window){
                for(int s = 0; s < current_scores.size(); s++){
                      current_scores[s] += score_calculators[s].score();
                      score_steps++;
                }
            }
        }

        if(i > 0 && i%optimize_period == 0){
            for(int s = 0; s < current_scores.size(); s++){
                for(auto& target : score_calculators[s].targets){
                    target->opt.update(target->hp, current_scores[s]/score_steps); 
                    target->hp = target->opt.propose();
                }
            }
            current_scores = vector<double>(score_calculators.size(), 0.0);
            score_steps = 0;
        }
        get<DataManager::Dataset>(data_source).updateCurrentValues(this);

        if(out_file_name != "") for(double score : current_scores) fout << i << "," << (score/((1+i%optimize_period)*test_window)) << "\n";
    }
    if(out_file_name != "") fout.close();
}
void DataManager::runNethackOnline(int n_games = 300, int verb = 69){
    DataManager::NethackManager& nh = get<DataManager::NethackManager>(data_source);
    nh.launchNetHack();
    int game = 0;
    string message;
    double score = -1.0;
    if(verb == 0) nh.watch = false;

    while (game <= n_games) {
        nh.step(this);     
        this_thread::sleep_for(50ms);

        shared_network->neuronFiring();
        clampData();
        shared_network->updateTrace();
        for(auto& net : shared_network->sub_networks) net->adj.updateAdj();
        
        nh.sendAction(this);
        message = nh.buffer;
        nh.buffer.clear();
        if(verb >= 1){
            message.append("\n NETS: ");
            for(auto& net : shared_network->sub_networks) message.append(format(" {}|", net->networkString()));
            message.append(format("\n GAME : {}", game));
            message.append(format("\n LAST SCORE: {}", score));
        }
        if(verb >= 2){
            message.append("\n HPS (lr, reg, entropy_factor, decay, u_decay, det, firing_value, c_factor, alpha):\n");
            for(auto& net : shared_network->sub_networks){
                    for(int p = 0; p < net->hp.size(); p++) message.append(format("{:.3},", net->hp[p]));
                    message.append(" || ");
            }   
        }
        if(verb >= 3){
            message.append(" ADJ MATRICES: \n");
            for(auto& net : shared_network->sub_networks) message.append(format(" {}|", net->adjString()));
        }

        if(verb > 0){ 
            write(STDOUT_FILENO, "\x1B[2J\x1B[H", 6);  // Clear screen and reset cursor
            write(STDOUT_FILENO, message.c_str(), message.length());
        }

        if (nh.checkDeath()) {
                score = nh.getScore();

            for (auto& target : shared_network->sub_networks)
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


void DataManager::runPlayground(size_t iterations, size_t window, bool optimize, int verb){

    for(unique_ptr<DataTerminal>& terminal : terminals) terminal->clamped = terminal->calibration;

    for(size_t i = 0; i < iterations; i++){
        get<DataManager::Playground>(data_source).reset(this);
        double av_reward = 0;
        for(size_t t = 0; t < window; t++){

            clampData();
            shared_network->neuronFiring();
            clampData();

            get<DataManager::Playground>(data_source).applySwitches(this);
            shared_network->updateTrace();
            
            double reward = get<DataManager::Playground>(data_source).reward();
            for(auto& net : shared_network->sub_networks) for(auto& neuron : net->neurons) neuron->reward = reward;
            for(auto& net : shared_network->sub_networks) net->adj.updateAdj();
            av_reward += reward;


            string message = format("ITERATION {}/{} , reward {}|\n", i, iterations, reward);
            if(verb > 0){
                message.append("\nSWITCHES: ");
                for(DataManager::Playground::Switch s : get<DataManager::Playground>(data_source).switches) message.append(format(" reward {}, flipped {} \n", s.reward , s.flipped ? "ON" : "OFF"));
            }
            if(verb >= 4){
                message.append(" HyperParameters (lr, reg, entropy_factor, decay, u_decay, det, firing_value, c_factor): \n");
                for(auto& net : shared_network->sub_networks){
                    for(int p = 0; p < net->hp.size(); p++) message.append(format(" {:.3},", net->hp[p]));
                    message.append("\n");
                }
            }
            if(verb >= 3){
                message.append(" ADJ MATRICES: \n");
                for(auto& net : shared_network->sub_networks) message.append(format(" {}|", net->adjString()));
            }if(verb >= 2){
                message.append("\n NETS: ");
                for(auto& net : shared_network->sub_networks) message.append(format(" {}|", net->networkString()));
            }
           progress_bar(i*window + t, iterations*window, message);
        }
        if(optimize){
            av_reward /= window;
            for (auto& target : shared_network->sub_networks)
            {
                target->opt.update(target->hp, 1.0 - 0.5*pow(1 - av_reward, 2.0));
                target->hp = target->opt.propose();
            }
        }
    }
}

void DataManager::runLogicTest(size_t iterations, size_t window, size_t rest_time, vector<vector<vector<uint8_t>>> dataset, int optimize_period, string out_file_name){
    //dataset is [rule/transmitter][datapoint][bit]-shaped

    fstream fout;

    if(out_file_name != ""){
        fout.open(out_file_name);
        fout << "Iteration, score,\n";
    }

    for(size_t i = 0; i < iterations; i++){
        for(auto& rule : get<DataManager::LogicTest>(data_source).rules) rule.transmitter->clamped = true;
        double reward_sum = 0;

        for(size_t d = 0; d < dataset.size(); d++){ 
            for(size_t t = 0; t < window; t++){
                string message = format("ITERATION {}/{} , reward {}|\n", i, iterations, reward_sum/((1+d)*(1+t)));
                message.append("\n NETS: ");
                for(auto& net : shared_network->sub_networks) message.append(format(" {}|", net->networkString()));
                progress_bar(i*window + t, iterations*window, message);
                
                for(size_t r = 0; r < get<DataManager::LogicTest>(data_source).rules.size(); r++) get<DataManager::LogicTest>(data_source).rules[r].transmitter->values = dataset[r][d];
                clampData();
                shared_network->neuronFiring();
                clampData();
                shared_network->updateTrace();

                //per neuron reward so return a vector like {Nan, Nan, ..., reward_actual_value, Nan, ...} so the clamped neurons learn via reinforcement and the others rearrange
                
                //with playground for now it's all applied to the whole network so now let's try to uhm I am so bored
                for(auto& rule : get<DataManager::LogicTest>(data_source).rules){ 
                    //WARNING: assuming each terminal is delegated to only one network so I'll just check the first neuron and the first network it belongs to
                    double reward = rule.logicScore(this);
                    for(auto& neuron : rule.transmitter->coordinates[0]->members[0]->neurons) neuron->reward = reward; //I am in constant pain
                    for(auto& neuron : rule.receiver->coordinates[0]->members[0]->neurons) neuron->reward = reward; //Wa how did you guess that I'm not a professional programmer?
                    
                    reward_sum += reward/get<DataManager::LogicTest>(data_source).rules.size();
                }
                for(auto& net : shared_network->sub_networks) net->adj.updateAdj();
            
            }
            for(size_t rest = 0; rest < rest_time; rest++){
                for(auto& rule : get<DataManager::LogicTest>(data_source).rules) rule.transmitter->clamped = false;
                shared_network->neuronFiring();
                shared_network->updateTrace();
            }
        }

        if(out_file_name != "")         fout << iterations << "," << reward_sum/((1+dataset.size())*(1+window)) <<"\n";


        if(i > 0 && i%optimize_period == 0){
            reward_sum /= window;
            for (auto& target : shared_network->sub_networks)
            {
                target->opt.update(target->hp, 1.0 - 0.5*pow(1 - reward_sum/((1+dataset.size())*(1+window)), 2.0));
                target->hp = target->opt.propose();
            }
        }
    }

    if(out_file_name != "") fout.close();
}

