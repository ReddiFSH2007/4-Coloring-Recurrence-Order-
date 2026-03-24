#pragma GCC optimize("O3,unroll-loops")
#pragma GCC target("avx2,bmi,bmi2,lzcnt,popcnt")
#include <iostream>
#include <vector>
#include <chrono>
#include <random>
#include <omp.h>
#include <iomanip>
#include <ext/pb_ds/assoc_container.hpp>

using namespace std;
using namespace __gnu_pbds;

const uint32_t MOD = 1e9 + 7;

struct custom_hash {
    static uint64_t splitmix64(uint64_t x) {
        x += 0x9e3779b97f4a7c15;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9;
        x = (x ^ (x >> 27)) * 0x94d049bb133111eb;
        return x ^ (x >> 31);
    }
    size_t operator()(uint64_t x) const {
        static const uint64_t FIXED_RANDOM = chrono::steady_clock::now().time_since_epoch().count();
        return splitmix64(x + FIXED_RANDOM);
    }
};

long long power(long long base, long long exp) {
    long long res = 1;
    base %= MOD;
    while (exp > 0) {
        if (exp & 1) res = (res * base) % MOD;
        base = (base * base) % MOD;
        exp >>= 1;
    }
    return res;
}

long long modInverse(long long n) { return power(n, MOD - 2); }

vector<long long> berlekamp_massey(const vector<long long>& s) {
    vector<long long> C = {1}, B = {1};
    int L = 0, m = 1;
    long long b = 1;
    int progress_interval = max(1, (int)s.size() / 100);

    for (size_t i = 0; i < s.size(); ++i) {
        if (i % progress_interval == 0 || i == s.size() - 1) {
            double percent = (double)(i + 1) / s.size() * 100.0;
        }

        long long d = 0;
        if (L > 2000) {
            long long d_shared = 0;
            #pragma omp parallel
            {
                unsigned long long d_local = 0;
                #pragma omp for schedule(static, 2048)
                for (int j = 0; j <= L; ++j) {
                    d_local += (unsigned long long)C[j] * s[i - j];
                    if (d_local >= 1700000000000000000ULL) d_local %= MOD;
                }
                #pragma omp critical
                { d_shared = (d_shared + d_local) % MOD; }
            }
            d = d_shared;
        } else {
            unsigned long long d_fast = 0;
            for (int j = 0; j <= L; ++j) {
                d_fast += (unsigned long long)C[j] * s[i - j];
                if (d_fast >= 1700000000000000000ULL) d_fast %= MOD;
            }
            d = d_fast % MOD;
        }

        if (d == 0) {
            m++;
        } else {
            vector<long long> T = C;
            long long c_val = (d * modInverse(b)) % MOD;
            while (C.size() <= B.size() + m) C.push_back(0);
            #pragma omp parallel for schedule(static, 2048) if(B.size() > 2000)
            for (int j = 0; j < (int)B.size(); ++j) {
                C[j + m] = (C[j + m] - c_val * B[j]) % MOD;
                if (C[j + m] < 0) C[j + m] += MOD;
            }
            if (2 * L <= (int)i) { L = i + 1 - L; B = T; b = d; m = 1; } 
            else { m++; }
        }
    }
    C.resize(L + 1);
    return C;
}

inline uint64_t get_canonical(uint64_t state, int m) {
    int mapping[4] = {-1, -1, -1, -1};
    int next_color = 0;
    uint64_t canonical = 0;
    for (int i = m - 1; i >= 0; --i) {
        int c = (state >> (i << 1)) & 3;
        if (mapping[c] == -1) mapping[c] = next_color++;
        canonical = (canonical << 2) | mapping[c];
    }
    return canonical;
}

void init_dfs_layer0(int idx, int last_c, int max_c, uint64_t curr, int m, 
                     gp_hash_table<uint64_t, int, custom_hash>& canonical_to_id, 
                     vector<uint64_t>& unique_states,
                     vector<uint32_t>& v_init) {
    if (idx == m) {
        uint64_t cid = get_canonical(curr, m);
        uint32_t weight = (max_c == 0) ? 4 : (max_c == 1) ? 12 : 24;
        auto it = canonical_to_id.find(cid);
        if (it == canonical_to_id.end()) {
            canonical_to_id[cid] = unique_states.size();
            unique_states.push_back(cid);
            v_init.push_back(weight);
        } else {
            v_init[it->second] = (v_init[it->second] + weight) % MOD;
        }
        return;
    }
    int limit = min(3, max_c + 1);
    for (int c = 0; c <= limit; ++c) {
        if (idx > 0 && c == last_c) continue;
        uint64_t next_curr = curr | ((uint64_t)c << ((m - 1 - idx) << 1));
        init_dfs_layer0(idx + 1, c, max(max_c, c), next_curr, m, canonical_to_id, unique_states, v_init);
    }
}

void solve(int m, int N_TERMS) {
    auto start_time = chrono::high_resolution_clock::now();
    vector<uint64_t> layer_states[22];
    gp_hash_table<uint64_t, int, custom_hash> layer_map[22];
    vector<uint32_t> csr_row_ptr[22], csr_col_idx[22];
    vector<uint32_t> v_init;

    init_dfs_layer0(0, -1, 0, 0, m, layer_map[0], layer_states[0], v_init);

    for (int row = 0; row < m; ++row) {
        int target_layer = (row == m - 1) ? 0 : row + 1;
        vector<vector<uint32_t>> temp_adj;

        for (int i = 0; i < (int)layer_states[row].size(); ++i) {
            uint64_t state = layer_states[row][i]; 
            int c_old = (state >> ((m - 1 - row) << 1)) & 3;
            int c_up = (row == 0) ? -1 : ((state >> ((m - 1 - (row - 1)) << 1)) & 3);

            for (int c_new = 0; c_new < 4; ++c_new) {
                if (c_new == c_old || c_new == c_up) continue;
                uint64_t next_state = state & ~(3ULL << ((m - 1 - row) << 1)); 
                next_state |= ((uint64_t)c_new << ((m - 1 - row) << 1)); 
                uint64_t can_next = get_canonical(next_state, m); 

                int next_id;
                auto it = layer_map[target_layer].find(can_next);
                if (it == layer_map[target_layer].end()) {
                    next_id = layer_states[target_layer].size();
                    layer_map[target_layer][can_next] = next_id;
                    layer_states[target_layer].push_back(can_next);
                } else {
                    next_id = it->second;
                }
                while(temp_adj.size() <= next_id) temp_adj.push_back({});
                temp_adj[next_id].push_back(i);
            }
        }

        int next_size = layer_states[target_layer].size();
        csr_row_ptr[row].assign(next_size + 1, 0);
        size_t total_edges = 0;
        for(auto& adj : temp_adj) total_edges += adj.size();
        csr_col_idx[row].reserve(total_edges);

        for (int i = 0; i < next_size; ++i) {
            csr_row_ptr[row][i] = csr_col_idx[row].size();
            if (i < (int)temp_adj.size()) {
                for (uint32_t prev_id : temp_adj[i]) csr_col_idx[row].push_back(prev_id);
            }
        }
        csr_row_ptr[row][next_size] = csr_col_idx[row].size();
        csr_col_idx[row].shrink_to_fit(); 

        if (row != 0) layer_map[row].clear();
    }

    int num_initial_states = layer_states[0].size();
    mt19937 rng(42);
    uniform_int_distribution<uint32_t> dist(1, MOD - 1);
    vector<uint32_t> random_weights(num_initial_states);
    for (int i = 0; i < num_initial_states; ++i) random_weights[i] = dist(rng);

    vector<long long> sequence;
    sequence.reserve(N_TERMS);
    vector<vector<uint32_t>> v_layers(m + 1);
    for (int row = 0; row <= m; ++row) {
        v_layers[row].resize(layer_states[row == m ? 0 : row].size(), 0);
    }
    for (int i = 0; i < num_initial_states; ++i) v_layers[0][i] = v_init[i];

    int progress_interval = max(1, N_TERMS / 100);
    for (int n = 0; n < N_TERMS; ++n) {
        uint64_t current_sum = 0;
        const uint32_t* v_l0 = v_layers[0].data();
        const uint32_t* rw = random_weights.data();
        for (int i = 0; i < num_initial_states; ++i) {
            current_sum = (current_sum + (uint64_t)v_l0[i] * rw[i]) % MOD;
        }
        sequence.push_back(current_sum);

        for (int row = 0; row < m; ++row) {
            int next_sz = layer_states[row == m - 1 ? 0 : row + 1].size();
            const uint32_t* r_ptr = csr_row_ptr[row].data();
            const uint32_t* c_idx = csr_col_idx[row].data();
            const uint32_t* v_in = v_layers[row].data();
            uint32_t* v_out = v_layers[row + 1].data();

            #pragma omp parallel for schedule(static, 512)
            for (int i = 0; i < next_sz; ++i) {
                uint32_t start = r_ptr[i];
                uint32_t end = r_ptr[i + 1];
                uint64_t s = 0;
                for (uint32_t p = start; p < end; ++p) s += v_in[c_idx[p]];
                v_out[i] = s % MOD;
            }
        }
        v_layers[0].swap(v_layers[m]); 
    }
    vector<long long> C = berlekamp_massey(sequence);
    auto end_time = chrono::high_resolution_clock::now();
    cout << C.size() - 1 << " ";
}

int main() {
    long long d[] = {0, 1, 1, 2, 3, 7, 13, 32, 70, 179, 435, 1142, 2947, 7889, 
                     21051, 57192, 155661, 427795, 1179451, 3271214, 9102665, 25434661};

    for (int m=1; m<=17; ++m)solve(m, 2*d[m] + 50); 

    return 0;
}
