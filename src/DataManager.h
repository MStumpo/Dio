#pragma once
#include <vector>
#include <random>
#include <cmath>
#include <algorithm>
#include <memory>
#include <variant>

#include "Network.h"
#include "SharedNetwork.h"
#include "HyperOptimizer.h"
#include "HyperParameters.h"
#include "DataTerminal.h"

using namespace std;

struct DataManager
{
    DataManager(SharedNetwork* net);
    SharedNetwork* shared_network;
    vector<unique_ptr<DataTerminal>> terminals;
    void createNewTerminal(int id, size_t size, bool calibration);
    void bindTerminalNeurons(size_t terminal_index, size_t network_index, vector<size_t> neuron_indexes, vector<bool> calibration);

    struct ScoreCalculator
    {
        vector<DataTerminal*> terminal_ptrs;
        vector<double> weights;
        vector<Network*> targets;
        double score();
        ScoreCalculator(vector<DataTerminal*> ts, vector<double> w, vector<Network*> ts2) : terminal_ptrs(ts), weights(w), targets(ts2) {}; //calculates score of neuron values (unclamped) vs terminal values 
    };
    vector<ScoreCalculator> score_calculators;
    void createScoreRule(vector<int> ids, vector<double> weights, vector<int> eval_ids); //first ids is terminal

    struct Dataset{
        Dataset(DataManager* manager, string p);
        vector<vector<vector<uint8_t>>> dataset; //[terminal ID][data index][bit]
        vector<bool> shuffle; //Same index as terminal ID
        int current_iteration = 0;
        void updateCurrentValues(DataManager* manager);
    };

    struct NethackManager{
        const int ROWS = 24;
        const int COLS = 80;
        const int N = 50;
        const int BITS_PER_CELL = 2;
        const int TIMEOUTMAX = 20;

        const double K = 10000;

        const vector<char> actions = {'.',',','h','f','j','k','n','l','y','u','b','q','d','>','<'};

        const vector<char> visible_cells = {'#', '$', '|', '@', 'a', 'f'};

        const int BITS_PER_ACTION = 4;

        inline int bit_idx(int r, int c, int b) {
            //this is for a grid view
            return (r * N + c) * BITS_PER_CELL + b;
        }
        NethackManager(DataManager* manager, vector<int> input_indexes, int output_index);
        void launchNetHack();
        void step(DataManager* manager);                    
        void sendAction(DataManager* manager); 
        void initPTY();
        void parseScreen();
        void resetGame();
        bool checkDeath();
        void readScreen();
        vector<int> input_nets;
        int output_net;

        double getScore();
        // PTY / process
        int master_fd;
        pid_t nh_pid;
        bool watch = true;
        int turn_count = 0;
        int timeout = 0;
        string buffer;
        // cached binary state
        vector<uint8_t> screen_bits;
    };

    struct Playground{
        struct Switch{
            DataTerminal* transmitter;
            vector<vector<uint8_t>> triggers;
            size_t receiver_id;
            bool clamper; //if the receiver terminal wasn't clamped before it becomes clamped when the switch is flipped; this is permanent until reset
            bool flipped;
            double reward;
            Switch(DataTerminal* transmit, vector<vector<uint8_t>> trig, bool clamps = false, double rew = 0): 
            transmitter(transmit), triggers(trig), clamper(clamps), reward(rew){};
        };

        vector<Switch> switches;

        Playground();
        double reward();
        void reset(DataManager* manager);
        void applySwitches(DataManager* manager);
    };


    struct LogicTest{
        struct LogicRule{
            DataTerminal* transmitter; //clamps on transmitter
            DataTerminal* receiver; //listens on receiver; all bits should be either 0 or 1 depending on the operation result
            int operation = 0; //0: identity; 1: NOT; 2: AND; 3: OR; 4: XOR; 5: XAND
            LogicRule(DataTerminal* transmit, DataTerminal* rec, int  op = 0): transmitter(transmit), receiver(rec), operation(op){};
            double logicScore(DataManager* manager);
        };

        vector<LogicRule> rules;
        
    };

    variant<monostate, Dataset, NethackManager, Playground, LogicTest> data_source;
    void makeDatasetManager(string p);
    void makeNethackManager(vector<int> input_indexes, int output_index);
    void makePlayground();
    void makeLogicTest();
    void clampData();
    void runDataset(int iterations, int train_window, int test_window, int null_window, int optimize_period , int verb, string out_file_name);
    void runNethackOnline(int n_games, int verb);
    void runPlayground(size_t iterations, size_t window, bool optimize, int verb);
    void runLogicTest(size_t iterations, size_t window, size_t rest_time, vector<vector<vector<uint8_t>>> dataset, int optimize_period, string out_file_name);

};
