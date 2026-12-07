# AGENTS.md — LLM_from_scratch

<!-- architect:rules start — shared rules, edited in The_Architect/rules/AGENTS.rules.md -->

## Contribution rules

1. **This file is not an agentic dump.** Its rules are entered only by a
   human: in writing, or by dictation assisted by an agent.
2. **Follow a proper software development life cycle.** Every feature and
   every bug has proper requirements, a proper specification and a proper
   implementation, and everything lands by merge request. A merge request
   may be reviewed by an agent, depending on its severity and the size of
   the change, but not necessarily.
3. **Requirements and specifications may be written by the planning agent
   or by a human.**
4. **Humans or agents write the code, after proper adherence to the
   software development life cycle.** Keep the build and the tests honest;
   write the docs.
5. **Requirements and specification are different things, and everyone,
   human or agent, keeps them apart.** A requirement says what the system
   must do, in general terms, and names no technology. A specification is
   the specific instance of the requirements that led to the current
   program; it names the technology. A technology is named in a
   requirement only when the system is defined by it: if the system must
   run on Linux, Linux is in the requirements; if it happens to be written
   in Python, Python is in the specification.
6. The input of every plan is a human written objective 
   **Name every plan after its objective, and list every plan in
   `plans.csv`.** A plan file is in the `plans/` directory and is named
    `objective-<N>-<short-name>.md`. `<N>` is the number of the objective
   in the Objectives/ folder. No other plan name is allowed.
   `plans.csv` is in the project root and has one row for each plan, with
   these columns: `name`, `location`, `summary`, `date`, `implemented`,
   `commit`. `implemented` is `yes` or `no`. `commit` holds the commit
   that implemented the plan, and is empty while `implemented` is `no`.
   The agent that writes a plan adds its row in the same merge request.
   The agent that implements the plan updates its row.
7. Every Objective.md should follow the following general template 
   Objective section, that states the objective of the task, regardless of how small it is
   a Context  section provides context and contains resources for the agent to use that are predefined
   an approach section a human preferred approach to solve the problem, it can be left empty
   skills : specific agentic skills to use 
   expected outcome : Human defined outcome
   Done when : tell the agents what are the needed output to achieve the goal
8. **Update the workspace status with artifacts.** The workspace status is
   the report that The_Architect writes every morning. Publish the status
   of the day as an artifact. Update the artifact of the plan to match it.
   The artifacts take the place of a direct entry in the report.
9. **Start from the GitHub issues.** All work starts from an
   issue in the GitHub repository of the project. If no issue
   exists for the work, the agent writes one first. When a new
   session starts in a repository, the agent lists the open
   issues of that repository and reminds the human of them.
10. **Agents never write code unless the specification describes that
    code in written English, and only after the explicit instruction of
    the human.**
11. **Delete each branch after its merge, and keep each open branch
    current.** When the pull request of a branch is merged into the main
    branch, the agent deletes that branch, on GitHub and on the local
    computer. No merged branch stays. While a branch is not merged into
    the main branch, the agent keeps it up to date with the main branch,
    so that it does not become stale.

## Communication

**If something can be explained with a picture, a graph, a workflow or an
animated GIF, do it before writing.**

**Write in ASD-STE100, Simplified Technical English, the aerospace
standard.** At least 80% of the text follows it; connective words may be
added if needed.

<!-- architect:rules end -->

## Objective

LLM_from_scratch is part of EVA. Its objective is to learn the internals of a
large language model by building one from scratch, from the first principle
to a model that runs.

The language is C++, standard 23 and above. The project is defined by this
choice.

## Source references

- Stanford's course on language modeling from scratch (CS336).
- Andrej Karpathy's work on building language models from scratch.
