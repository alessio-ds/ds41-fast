// Host test of the lines of the decode step that give several chats at once their copied drafts (DS41_EDIT_COPY_CHATS,
// DS41_COPY_DRAFT_CHATS). tests/extract_methods.py cuts them out of the engine, so the lines that ship run here.
#include "../include/ds41_c1_adaptive_depth.hpp"
#include "../include/ds41_dspark_adapt_blk.hpp"
#include "../include/ds41_edit_copy.hpp"
#include "../include/ds41_profiled_budget.hpp"
#include "../include/ds41_prompt_lookup.hpp"
#include "../include/ds41_request_spec_state.hpp"
#include "../include/ds41_spec.hpp"
#include "../include/ds41_spec_memory.hpp"
#include "../include/ds41_spec_trace.hpp"
#include "../include/ds41_stochastic_sam.hpp"
#include "../include/ds41_tp2_dynamic_k.hpp"
#include "edit_copy_toy.hpp"

#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <unistd.h>

namespace ds41::runtime { inline constexpr int kMaxSpecK = ds41::kv_layout::kMaxSpecK; }
namespace adapt = ds41::adapt_blk;
using ds41::edit_copy::EditCopy;
using ds41::edit_copy::Offer;

static long g_fail = 0;
#define CHECK(c, ...) do { if (!(c) && ++g_fail < 20) { std::printf("FAIL %s:%d %s: ", __FILE__, __LINE__, #c); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

// What a call writes to the log.
template <typename Call>
static std::string logged(const Call& call) {
    std::FILE* file = std::tmpfile();
    std::fflush(stderr);
    const int log = dup(2);
    dup2(fileno(file), 2);
    call();
    std::fflush(stderr);
    dup2(log, 2);
    close(log);
    std::string text;
    std::rewind(file);
    for (int c; (c = std::fgetc(file)) != EOF;) text.push_back(static_cast<char>(c));
    std::fclose(file);
    return text;
}

struct Request {
    std::unique_ptr<EditCopy> edit_copy;
    std::unique_ptr<ds41::pld::PromptLookup> pld_index;
    ds41::CopyPredictionDrafter copy_drafter;
    ds41::AdaptiveWideCopyPolicy wide_copy_policy;
    ds41::RequestSpecState spec_state;
    uint32_t spec_verify_step = 0;
    int next_pos = 0, generated = 0;
    struct { int max_tokens = 1000; uint64_t seed = 1; } params;
};
struct Planner {
    ds41::tp2::DeadRowsTauConfig dead;
    const auto& dead_rows_cfg() const { return dead; }
    double p_cold_ewma() const { return 0.1; }
};
struct Engine {
    std::map<uint64_t, Request> reqs;
    ds41::edit_copy::Config edit_copy_cfg;
    Planner tp2_dynamic_k;
    ds41::stoch_sam::StochasticSamConfig stoch_sam_cfg;
    uint64_t b18_epoch = 0;
    bool copy_draft_enabled = true;
    int copy_draft_max_chats = 0;
    int copy_draft_min_len = 2;
};

struct Text { std::vector<int32_t> prompt, answer; };
// Lists of records. Every second answer repeats its prompt, the others change a key in each record.
static std::vector<Text> texts(Toy& toy) {
    std::vector<Text> out;
    for (int k = 0; k < 12; ++k) {
        std::string prompt, answer;
        for (int i = 0; i < 30; ++i) {
            const auto line = [&](const char* key) {
                return "{\"id\": " + std::to_string(100 + k * i) + ", \"" + key + "\": \"item" + std::string(1, static_cast<char>('a' + k)) +
                       "\", \"open\": " + (i % 3 ? "true" : "false") + "}\n";
            };
            prompt += line("name");
            answer += line(k % 2 ? "name" : "title");
        }
        out.push_back({toy.encode(prompt), toy.encode(answer)});
    }
    return out;
}

// One step after the other with 2 to 9 chats: from the chances of the drafter to the rows of the pass.
static void test_steps(int steps, uint32_t seed) {
    std::mt19937 rng(seed);
    const auto pick = [&](int a, int b) { return a + static_cast<int>(rng() % static_cast<uint32_t>(b - a + 1)); };
    const auto one_in = [&](int n) { return pick(1, n) == 1; };
    const auto part = [&] { return static_cast<float>(rng() >> 8) * 0x1p-24f; }; // the same with every standard library
    Toy toy;
    const auto pool = texts(toy);
    struct { long behind, instead, cut, dead, dead_behind, probes, long_ones, two_long, none_planned; int most; } seen{};

    for (int step = 0; step < steps; ++step) {
        Engine state;
        Engine* engine = &state;
        const int chats = pick(2, 9), max_model_len = 1000;
        engine->edit_copy_cfg = {one_in(4) ? pick(2, 14) : 15, one_in(8) ? pick(0, 8) : 8};
        const bool tp2_gov_step = one_in(2), profiled_budget_step = !one_in(20), profiled_budget_multi = profiled_budget_step;
        const bool budget_prices = tp2_gov_step && one_in(2), tree_v2_step_planned = false;
        const struct { bool stream_prices = false; } step_tree_cost_v2;
        engine->tp2_dynamic_k.dead.enabled = true;
        engine->tp2_dynamic_k.dead.tau = one_in(2) ? 0.25 : 0.9;
        const int pre_partition_elig_count = chats;
        const int probe = one_in(10) ? pick(0, chats - 1) : -1;
        const auto is_tp2_probe = [&](const auto& sds) { return static_cast<int>(sds.req_id) == probe; };
#include "chats.inc"
        const bool several = profiled_budget_step && engine->edit_copy_cfg.max_chats >= 2 && chats <= engine->edit_copy_cfg.max_chats;
        CHECK(edit_copy_chats_step == several, "%d chats, at most %d", chats, engine->edit_copy_cfg.max_chats);

#include "slot.inc"
        ;
        struct Want { std::vector<int32_t> drafted, tokens; std::vector<float> conf; Offer offer = Offer::kNoCopy; int room = 0, planned = 0; };
        std::vector<SpecDecodeSlot> dec_slots;
        std::vector<Want> want(static_cast<size_t>(chats));
        std::vector<int> depth(static_cast<size_t>(chats));
        int max_k_neural = 0;
        for (int& k : depth) max_k_neural = std::max(max_k_neural, k = pick(0, 7));
        const int max_spec_k_cap = max_k_neural;

        // The drafter: right up to some token, then others. The rows of draft_toks are as wide as its deepest draft.
        std::vector<int32_t> draft_toks;
        std::vector<float> draft_confs;
        for (int b = 0; b < chats; ++b) {
            const Text& t = pool[static_cast<size_t>(pick(0, 11))];
            Want& w = want[static_cast<size_t>(b)];
            const auto at = static_cast<size_t>(pick(1, 200));
            Request& r = engine->reqs[static_cast<uint64_t>(b)];
            r.edit_copy = std::make_unique<EditCopy>(tokenizer(toy));
            for (size_t i = 0; i < at; ++i) ds41::edit_copy::commit(r.edit_copy, t.prompt, t.answer[i]);
            r.edit_copy->catch_up();
            r.generated = static_cast<int>(at);
            r.params.max_tokens = one_in(5) ? r.generated + pick(1, 12) : 1000;
            r.next_pos = one_in(7) ? max_model_len - pick(2, 10) : 500;
            w.room = std::max(0, std::min(max_model_len - 1 - r.next_pos, r.params.max_tokens - r.generated - 1));
            const int k_slot = w.planned = std::min(depth[static_cast<size_t>(b)], w.room);

            SpecDecodeSlot sds{};
            sds.req_id = static_cast<uint64_t>(b);
            sds.k_slot = k_slot;
            if (k_slot > 0) {
                sds.neural_idx = static_cast<int32_t>(draft_toks.size() / static_cast<size_t>(max_k_neural));
                const float good = part();
                bool lost = false;
                for (int j = 0; j < max_k_neural; ++j) {
                    lost = lost || part() > good;
                    draft_toks.push_back(lost ? 4 + pick(0, 20) : t.answer[at + static_cast<size_t>(j)]);
                    draft_confs.push_back(good);
                    if (j < k_slot) { w.drafted.push_back(draft_toks.back()); w.conf.push_back(good); }
                }
            }
            const bool copy_sampler_ok = !one_in(8);
#include "may.inc"
            CHECK(sds.offer_copy == (several && copy_sampler_ok && b != probe && (k_slot > 0 || !tp2_gov_step)), "chat %d may get a copy", b);
            seen.none_planned += several && tp2_gov_step && k_slot == 0;
            dec_slots.push_back(std::move(sds));
        }

        // The chances. What the chat should get is what offer() says for its own text and its own drafts.
        std::vector<std::vector<float>> cg_surv_probs;
        int longest_copy = 0, longest = 0;
        for (auto& sds : dec_slots) {
            Want& w = want[sds.req_id];
            std::vector<float> surv, chances;
            float all = 1.f;
            for (const float c : w.conf) surv.push_back(all *= c);
            chances = surv;
            w.tokens = w.drafted;
            if (sds.offer_copy && profiled_budget_multi) {
                std::vector<int32_t> copy;
                w.offer = ds41::edit_copy::offer(engine->reqs.at(sds.req_id).edit_copy, std::min(engine->edit_copy_cfg.max_k, w.room),
                                                 w.drafted.empty() ? nullptr : w.drafted.data(), chances, copy);
                if (w.offer == Offer::kInstead) w.tokens = copy;
                if (w.offer == Offer::kBehind) w.tokens.insert(w.tokens.end(), copy.begin(), copy.end());
                if (w.offer != Offer::kNoCopy) longest = std::max(longest, static_cast<int>(w.tokens.size()));
            }
#include "offer.inc"
            CHECK(surv == chances, "the budget sees the chances of all drafts of chat %d", static_cast<int>(sds.req_id));
            CHECK(sds.k_slot == static_cast<int>(w.tokens.size()), "%d drafts, want %zu", sds.k_slot, w.tokens.size());
            cg_surv_probs.push_back(std::move(surv));
        }
        CHECK(longest_copy == longest, "longest copy %d, want %d", longest_copy, longest);

        // The rows.
        const ds41::profiled_budget::Config pcfg;
        const int max_rows_cap = pick(chats, 64);
        const float mean_ctx = 1000.f;
        const std::vector<float> finish_w;
#include "plan.inc"
        std::vector<int> pruned_ks = plan_rows(pcfg.cost).drafts;
        const std::vector<int> planned = pruned_ks;
        for (size_t i = 0; i < dec_slots.size(); ++i) {
#include "probe.inc"
#include "cut.inc"
        }
        std::vector<int> after_budget;
        for (const auto& sds : dec_slots) after_budget.push_back(sds.k_slot);
#include "dead.inc"

        int rows = 0, long_ones = 0;
        for (size_t i = 0; i < dec_slots.size(); ++i) {
            auto& sds = dec_slots[i];
            const Want& w = want[i];
            const bool is_probe = static_cast<int>(i) == probe;
            const int all = static_cast<int>(w.tokens.size()), asked = is_probe ? std::max(planned[i], 1) : planned[i];
            CHECK(after_budget[i] == std::min(all, asked), "chat %zu: %d drafts of %d, the budget gave %d", i, after_budget[i], all, asked);
            // Doomed rows: judged by the drafter's own tokens. If one of them goes, everything behind it goes.
            int left = after_budget[i];
            const int own = w.offer == Offer::kInstead ? 0 : std::min(left, static_cast<int>(w.drafted.size()));
            if (tp2_gov_step && !budget_prices && own > 0) {
                auto dead = engine->tp2_dynamic_k.dead;
                if (is_probe) dead.min_live_drafts = std::max(dead.min_live_drafts, 1u);
                const int live = static_cast<int>(ds41::tp2::live_draft_depth(static_cast<uint32_t>(own), w.conf.data(), dead, 0.1, false));
                if (live < own) { seen.dead_behind += left > own; left = live; ++seen.dead; }
            }
            CHECK(sds.k_slot == left, "chat %zu: %d drafts, want %d", i, sds.k_slot, left);
#include "split.inc"
            ds41::spec_trace::BatchStep::Request q{};
#include "trace.inc"
            const int neural = w.offer == Offer::kInstead ? 0 : std::min(left, static_cast<int>(w.drafted.size()));
            CHECK(sds.k_neural == neural && q.neural == neural, "chat %zu: %d of %d from the drafter, want %d, trace %d", i, sds.k_neural, sds.k_slot, neural, q.neural);
            const bool instead = w.offer == Offer::kInstead && left > 0;
            CHECK(sds.used_copy_draft == instead && (!instead || (sds.neural_idx == -1 && sds.draft_source == ds41::c1::DraftSource::EditCopy)), "chat %zu: whose drafts", i);
            CHECK(sds.k_slot <= w.room && sds.k_slot <= 15, "chat %zu: %d drafts, room for %d", i, sds.k_slot, w.room);
            for (int j = 0; j < sds.k_slot && j < all; ++j)
                CHECK(sds.draft_token_at(j, draft_toks, max_k_neural) == w.tokens[static_cast<size_t>(j)], "chat %zu: draft %d of %d", i, j, sds.k_slot);
            rows += sds.rows();
            long_ones += sds.rows() > 9;
            seen.most = std::max(seen.most, sds.k_slot);
            seen.behind += w.offer == Offer::kBehind && left > neural;
            seen.instead += instead;
            seen.cut += w.offer != Offer::kNoCopy && after_budget[i] < all;
            seen.probes += is_probe;
        }
        CHECK(rows <= std::max(max_rows_cap, chats) + (probe >= 0), "%d rows, limit %d", rows, max_rows_cap);
        seen.long_ones += long_ones;
        seen.two_long += long_ones >= 2;
    }
    std::printf("%d steps: %ld copies behind the drafter, %ld in its place, %ld shortened by the budget, %ld by doomed rows (%ld with a copy), "
                "%ld with more than 9 rows, %ld steps with two of these, %ld probes, %ld without planned drafts\n",
                steps, seen.behind, seen.instead, seen.cut, seen.dead, seen.dead_behind, seen.long_ones, seen.two_long, seen.probes, seen.none_planned);
    CHECK(seen.most == 15 && seen.behind && seen.instead && seen.cut && seen.dead_behind && seen.two_long && seen.probes && seen.none_planned, "every case came up");
}

// The word-for-word lookup in front of the drafter: with how many chats it runs, and that a chat with an offer skips it.
static void test_lookup() {
    Toy toy;
    const Text text = texts(toy)[1];
    // Whether the lookup drafts for one of `chats` chats.
    const auto drafts = [&](Engine* engine, int chats, bool offered) {
        struct { bool pld = false; } none;
        Request r;
        r.pld_index = std::make_unique<ds41::pld::PromptLookup>();
        r.pld_index->append_batch(text.prompt.data(), text.prompt.size());
        r.pld_index->append_batch(text.answer.data(), 40);
        r.next_pos = 500;
#include "slot.inc"
        ;
        SpecDecodeSlot sds{};
        sds.offer_copy = offered;
        const int pre_partition_elig_count = chats, active_decode = chats, k_slot = 5, max_k_pos = 100, max_k_gen = 100, draft_room = 60;
        const int draft_row_limit = 64, total_verify_rows = 0, rows_reserved = 0;
        const bool pld_c1_attempted = none.pld, allow_copy_slot = true, allow_stoch_sam_slot = false, binv_exact = true, can_exact_bv_slot = false;
        const bool adapt_wide_step = chats >= 8;
        bool any_block_verify_draft = false;
        const auto is_tp2_probe = [](const auto&) { return false; };
#include "rule.inc"
#include "lookup.inc"
        CHECK(!any_block_verify_draft, "greedy");
        CHECK(!sds.used_copy_draft || sds.draft_token_at(0, {}, 0) == text.answer[40], "the token that follows");
        return sds.used_copy_draft;
    };
    std::string log;
    const auto most = [&](const char* setting, bool enabled, bool offered) { // runs with 1 to this many chats
        Engine state;
        Engine* eng = &state;
        setting ? setenv("DS41_COPY_DRAFT_CHATS", setting, 1) : unsetenv("DS41_COPY_DRAFT_CHATS");
        log = logged([&] {
#include "read.inc"
        });
        unsetenv("DS41_COPY_DRAFT_CHATS");
        eng->copy_draft_enabled = enabled;
        int n = 0;
        for (int chats = 1; chats <= 16; ++chats) if (drafts(eng, chats, offered)) { CHECK(n == chats - 1, "%s: from 1 chat on", setting ? setting : "unset"); n = chats; }
        return n;
    };
    for (const char* any : {static_cast<const char*>(nullptr), "", "0", "16", "1000"}) CHECK(most(any, true, false) == 16, "%s: with any number", any ? any : "unset");
    CHECK(most("1", true, false) == 1 && most("2", true, false) == 2 && most("4", true, false) == 4 && most("8", true, false) == 8, "at most this many");
    CHECK(log.empty(), "a good number needs no line in the log");
    for (const char* bad : {"many", "4x", "-1", "99999999999999999999"})
        CHECK(most(bad, true, false) == 16 && log.find("DS41_COPY_DRAFT_CHATS is not a number") != std::string::npos, "%s: the default stays, and the log says so", bad);
    CHECK(most(nullptr, false, false) == 0 && most("4", false, false) == 0, "DS41_COPY_DRAFT=0: never");
    CHECK(most(nullptr, true, true) == 0 && most("4", true, true) == 0, "a chat that is offered a copy with changes does not ask it");
}

int main() {
    test_lookup();
    test_steps(1200, 1);
    if (g_fail) std::printf("%ld checks failed\n", g_fail);
    else std::printf("copies in the step: all checks passed\n");
    return g_fail != 0;
}
