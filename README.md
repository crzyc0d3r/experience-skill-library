# experience-skill-library

**Agent memory that stores *lessons* instead of *logs*, and measurably improves the agent that reads it.**

The usual way to give an agent memory is to save its trajectories and retrieve
similar ones later. That scales badly. A trajectory is long, almost entirely
redundant, and specific to one episode; ten of them push thousands of tokens
into the context window to convey a handful of ideas, and the noise often makes
the agent *worse*.

This repo implements the alternative end to end: compress experience into a
small **hierarchical skill library**, retrieve a few relevant entries per task,
and let the library keep growing from the failures that survive. Successful
episodes become strategic patterns; failed ones become concise lessons.

Everything runs offline in about a second, on the standard library alone. The
numbers below are produced by `python cli.py pipeline`, not quoted from anywhere.

```
stage                       validation success rate
--------------------------------------------------
0  no library                        36.7%
1  distilled skills                  51.7%
2  + recursive evolution             61.7%

absolute gain: +25.0%   relative gain: +68.2%

library
-------
  general skills        1
  task-specific skills  15
  lessons from failure  7
  total entries         23   (growth: 15 -> 23 -> 23)

context cost for one task
-------------------------
raw trajectory memory         867 tok  10 trajectories
distilled skill context       286 tok  6 skills
compression                   3.0x  581 tokens saved
```

Both halves of the claim matter and they are separable: the library has to make
the agent better *and* cost less context than the trajectories it replaces. A
library that helps but costs more has not earned its place.

This is a from-scratch reimplementation of the ideas in
[SkillRL](https://github.com/aiming-lab/SkillRL)
([paper](https://arxiv.org/abs/2602.08234)) — experience-based skill
distillation, a hierarchical skill bank, and recursive skill evolution — rebuilt
as something you can read in one sitting and run without a GPU. The on-disk JSON
schema matches theirs, so libraries are interchangeable.

## What it actually does

Watch the same task with and without the library (`python cli.py demo`). The
mug is inside a closed cabinet and the budget is 12 steps:

```
--- without skills: FAILURE in 12 steps [never_opened_container]
    take(egg)             You pick up the egg.
    goto(diningtable)     You arrive at the diningtable.
    goto(countertop)      You arrive at the countertop.
    goto(shelf)           You arrive at the shelf.
    goto(diningtable)     You arrive at the diningtable.      <- already been here
    goto(cabinet)         You arrive at the cabinet.          <- never looks inside
    goto(shelf)           You arrive at the shelf.            <- and here
    ... budget exhausted

--- with 4 retrieved skills: SUCCESS in 7 steps
    take(egg)             You pick up the egg.
    goto(cabinet)         You arrive at the cabinet.
    open(cabinet)         You open the cabinet. You see: mug, plate.
    put(cabinet)          You put the egg on the cabinet.
    take(mug)             You pick up the mug.
    goto(countertop)      You arrive at the countertop.
    put(countertop)       You put the mug on the countertop.
```

Nothing about the agent changed except the text it was given. The skills it
retrieved — *open closed containers before concluding an object is absent*,
*search likely places first* — came out of its own earlier failures.

## How it fits together

```mermaid
flowchart TD
    subgraph collect["1 · Collect"]
        ENV["envs/household.py<br/>deterministic simulator<br/>hidden objects · step budget"]
        POL["agent/policy.py<br/>policy conditioned on<br/>5 strategy switches"]
        ENV <--> POL
        POL --> TRAJ[("trajectories<br/>success + failure")]
    end

    subgraph distil["2 · Distil"]
        ATTR["skillbank/distill.py<br/>AttributionDistiller<br/>success rate on vs off"]
        TRAJ --> ATTR
        ATTR -->|"lift ≥ 0.10 everywhere"| GEN["general skills"]
        ATTR -->|"lift ≥ 0.08 in one category"| TS["task-specific skills"]
        ATTR -->|"failure signatures"| MIS["lessons"]
    end

    subgraph bank["3 · Store"]
        BANK["skillbank/schema.py<br/>SkillBank<br/>dedupe · ids · JSON"]
        GEN --> BANK
        TS --> BANK
        MIS --> BANK
    end

    subgraph use["4 · Retrieve"]
        RET["skillbank/retrieval.py<br/>template · lexical TF-IDF"]
        BANK --> RET
        RET --> CTX["a few skills,<br/>not a trajectory dump"]
        CTX -->|"behaviours_from_context"| POL
    end

    subgraph evolve["5 · Evolve"]
        EV["skillbank/evolve.py<br/>run validation<br/>group residual failures"]
        CTX --> EV
        EV -->|"mine found_at of<br/>successful episodes"| DYN["dyn_* learned search orders"]
        DYN --> BANK
    end

    TOK["skillbank/tokens.py<br/>skill context vs raw trajectories"]
    CTX -.-> TOK
    TRAJ -.-> TOK

    style BANK fill:#2d3748,color:#fff
    style TRAJ fill:#4a5568,color:#fff
    style CTX fill:#2b6cb0,color:#fff
    style DYN fill:#2f855a,color:#fff
```

The loop is genuinely recursive: skills added in round *n* change which tasks
fail in round *n+1*, so the next round sees a different failure set.

## Code map

| Path | Responsibility |
|---|---|
| `cli.py` | Entry point. Four subcommands: `pipeline`, `demo`, `inspect`, `retrieve`. |
| `envs/household.py` | The simulator. Locations, objects, closed containers, five task categories, a hard step budget, and a `Task` generator seeded for reproducibility. Illegal actions still cost a step — that is what makes bad strategy expensive. |
| `agent/policy.py` | The agent. `Behaviours` holds the five strategy switches; `rollout()` searches for the object and then walks an itinerary to process and deliver it. `_forgetful_order` models the backtracking of an agent with no memory of where it has been. Emits a `Trajectory` with the switches that were active and a `failure_signature`. |
| `skillbank/schema.py` | `Skill`, `Mistake`, `SkillBank`. The hierarchy (general / task-specific / mistakes), title-based deduplication, id allocation (`gen_`, `cle_`, `dyn_`…), JSON load and save. |
| `skillbank/distill.py` | Trajectories in, library out. `AttributionDistiller` measures each switch's success-rate lift and promotes it to a general or task-specific skill; failure signatures become lessons. `LLMDistiller` is the same contract backed by a chat model. Every emitted skill carries the counts that produced it. |
| `skillbank/retrieval.py` | Picking the slice to inject. `template` mode (keyword category detection) and `lexical` mode (TF-IDF cosine, implemented from scratch). `EmbeddingBackend` is the seam for a real sentence encoder. |
| `skillbank/evolve.py` | The recursive loop. Runs validation, groups residual failures, mines `found_at` from successful episodes into per-category search orders, and writes them back as `dyn_*` skills. `behaviours_from_context` is where retrieved text becomes policy. |
| `skillbank/tokens.py` | Context accounting: skill context vs. the raw trajectories a conventional memory would have stored. |
| `experiments/run_pipeline.py` | The four-stage experiment and its report. `collect_trajectories` randomises the switches per episode so the distiller has both sides of every comparison. |
| `tests/` | 61 tests: environment rules, policy termination, distillation thresholds, retrieval modes, evolution, and the end-to-end claim. |

### Where the pieces meet

Two seams carry the whole design:

- **`Behaviours`** (`agent/policy.py`) is the policy's only conditioning
  surface. Because a skill can *only* influence the agent by flipping one of
  five switches, "this skill caused that improvement" is a checkable statement
  rather than a story.
- **`behaviours_from_context`** (`skillbank/evolve.py`) turns retrieved text
  into those switches. With a real LLM agent this function disappears — the
  model reads the text and behaves differently on its own.

## Why the distiller is statistical, not an LLM

Successful episodes have to be turned into general statements somehow. The
upstream project asks a language model. This one measures instead: for each
strategy switch, the success rate of episodes where it was on against episodes
where it was off. A switch that clears the bar everywhere becomes a general
skill; one that only pays off inside a single category becomes task-specific.

That choice buys three things worth having in a repo you are reading to
understand the idea: the results are deterministic, the tests are meaningful,
and every skill carries its own evidence:

```json
{
  "skill_id": "gen_001",
  "title": "Satisfy Preconditions While Holding",
  "principle": "Apply every required state change while still holding the object, before travelling to the delivery receptacle.",
  "when_to_apply": "Every task, regardless of category.",
  "behaviour": "preconditions_first",
  "support": {
    "on_success_rate": 0.635, "off_success_rate": 0.525,
    "lift": 0.11, "episodes_on": 181, "episodes_off": 179
  }
}
```

`LLMDistiller` implements the same interface for when you want the model's
prose. It reads its key from the `SKILL_DISTILLER_API_KEY` environment variable,
takes a `call_model` callable, and is never exercised by the test suite. No key
is bundled and none is needed to run anything here.

## What evolution finds that distillation cannot

The attribution analysis can only answer *does switch X help?* It cannot answer
*where should the agent look first?* — that is an ordering, not a boolean, and
the evidence for it lives in the `found_at` field of successful trajectories
rather than in their success flag.

So the evolution step mines exactly that: per category, where the target object
actually turned up, emitted as a task-specific skill carrying an ordered list:

```
[dyn_001] Learned Search Order (clean): For this task family the target object is
most often found at: countertop, sinkbasin, cabinet, fridge, shelf, diningtable.
Sweep those locations in that order first.
```

That is the +10 points between stage 1 and stage 2 in the table at the top.

## Run it

```bash
git clone https://github.com/crzyc0d3r/experience-skill-library
cd experience-skill-library
python cli.py pipeline            # the full four-stage experiment
```

No installation step: the runtime is standard library only. For the tests:

```bash
pip install -r requirements.txt   # pytest
pytest                            # 61 tests, well under a second
```

Other commands:

```bash
python cli.py demo                       # one episode, with and without skills
python cli.py demo --index 5 --show 12   # a different task, more transitions
python cli.py pipeline --save bank.json  # keep the library
python cli.py inspect bank.json          # read it
python cli.py inspect bank.json --json   # raw JSON
python cli.py retrieve bank.json "put a clean mug on the shelf"
python cli.py pipeline --mode lexical --rounds 3 --train 200
```

Requires Python 3.9 or newer.

## Things worth knowing before you trust the numbers

- **The environment is a simulator, not a benchmark.** The absolute success
  rates mean nothing on their own; the gaps between the three stages are the
  result. Tightening `max_steps` widens them, loosening it collapses them
  (at a 30-step budget the distilled library already saturates at 100%).
- **Attribution over randomised switches is noisy**, because the switches
  interact — `preconditions_first` cannot matter in an episode where the object
  was never found. Lifts near the threshold move between seeds, so a switch may
  land as a general skill in one run and a task-specific one in the next. That
  is a real property of credit assignment on correlated interventions, not a
  bug, and it is why `DEFAULT_MIN_SUPPORT` exists.
- **The agent is a planner, not a language model.** That is what makes the
  experiment cheap and reproducible, and it is also the main thing separating
  this from the upstream work, which trains a 7B model with reinforcement
  learning. Treat this as the mechanism made legible, not as a replication of
  their results.

## Related work

- [SkillRL](https://github.com/aiming-lab/SkillRL) — the source of the three
  mechanisms implemented here, with the full RL training pipeline.
- [verl-agent / GiGPO](https://github.com/langfengQ/verl-agent) — the agent RL
  framework SkillRL builds on.
- [ALFWorld](https://github.com/alfworld/alfworld) — the text-based household
  benchmark whose task categories (`pick_and_place`, `clean`, `heat`, `cool`,
  `examine`) the simulator here borrows.

## License

MIT. See [LICENSE](LICENSE).
