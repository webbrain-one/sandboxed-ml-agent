# Sandboxed AI Agents with GPU Access: Simpler Than You Think

## A tutorial on building autonomous ML agents with Modal and OpenHands and its potential to Automate AI Research

 

## Introduction

*Note: This post was written with the assistance of AI.*

"***Humans won't build AGI, the Autonomous Researcher will.***"

In this tutorial, we'll explore how to create an ML agent with full autonomy in a sandboxed environment—one that ensures safety and isolation while providing access to powerful hardware like multiple GPUs. Such agents could potentially form the foundation of autonomous AI research and engineering, enabling systems that not only solve problems but also discover new insights and improvements on their own.

This work is part of [Ouroboros](https://github.com/August-murr/Ouroboros), a research project dedicated to exploring scalable search and compute methods to automate AI research and self-improvement.

## The Tools: Why We Chose Them

### Modal: Sandboxed Infrastructure with GPU Access

[Modal](https://modal.com) is an AI infrastructure provider that handles the heavy lifting of deployment and resource management. I chose Modal for this project for several key reasons:

- **Isolated Sandboxed Environment**: Each execution runs in a completely isolated container, providing strong security boundaries for agent operations.
- **Extremely Fast Cold Starts**: After the initial image build, subsequent sandbox launches are remarkably fast, enabling quick iteration and experimentation.
- **Flexible GPU Options**: A range of GPUs can be attached to each sandbox, from a single T4 (used for this agent) to 8x B200—with potential for multi-node scaling in the future.

That said, we must acknowledge the elephant in the room: GPUs are increasingly being treated as weapons-grade resources in our geopolitical landscape. Enabling agents with access to such powerful hardware is concerning. While I personally haven't experienced security issues with the agents' access to these resources, I'm relying on the sandboxing to provide sufficient containment against potential catastrophic misuse. This is an area where responsible design and careful monitoring are essential.

### OpenHands: Full Autonomy with Tools

[OpenHands](https://github.com/All-Hands-AI/OpenHands) is an agentic framework that provides the brains behind our autonomous agent. It's an excellent choice because:

- **Headless Mode**: The framework can run completely autonomously with provided instructions, requiring no interactive input. Perfect for agents operating in sandboxed environments.
- **Easy Installation and Setup**: OpenHands has straightforward installation and configuration, minimizing friction in getting started.
- **Unified API**: Their flexible API allows you to easily swap between different underlying LLM providers without rewriting core logic.

### MLEbench: Tasks, Data, and Evaluation

While often used as a benchmark, [MLEbench](https://mlebench.opendeployml.org/) provides much more than just evaluation metrics. It provides:

- **Kaggle Competition Datasets**: Access to real-world datasets from active Kaggle competitions.
- **Built-in Grading Mechanisms**: Automatic evaluation of agent solutions against expected outcomes.
- **Pre-configured Docker Environment**: A well-designed Docker image that includes all dependencies, instructions, and setup needed for the agent to work immediately.
- **Simple CLI Interface**: Command-line tools make it easy to prepare data and evaluate agent performance programmatically.

---

## Setup

Before we get to the agent itself, we need to set up three pieces of infrastructure: Modal for sandboxed execution, OpenHands for agent autonomy, and Kaggle credentials for dataset access. None of this is complicated, but getting it right upfront will save you a lot of friction later.

### Modal

Start by creating an account at [modal.com](https://modal.com). Once that’s done, install the Modal CLI locally and authenticate it with your account:

```bash
pip install modal
python3 -m modal setup
```

This will guide you through authentication and ensure your local environment can launch and manage Modal sandboxes. After this step, you shouldn’t need to think much about infrastructure again—Modal will take care of container builds, isolation, and GPU provisioning for you.

### OpenHands

You don’t actually need OpenHands installed locally to *run* the agent, since it will execute entirely inside the sandbox. However, you **do** need it once to generate the configuration file that contains your LLM provider settings and API keys. This lets the sandbox run fully headless, without any manual configuration.

Install OpenHands using `uv`:

```bash
uv tool install openhands --python 3.12
```

Then run it once interactively:

```bash
openhands
```

You’ll be prompted to choose an LLM provider and enter the corresponding API key. When the setup is complete, OpenHands will write a configuration JSON file to disk (typically under `~/.openhands/`). Locate this file, as we’ll inject it directly into the sandbox image later so the agent can authenticate automatically.

### Kaggle

MLEbench relies on the Kaggle API to download competition datasets. One important detail here is that MLEbench uses an older version of the Kaggle client, which expects the **legacy Kaggle JSON credentials**.

Make sure you’ve generated your Kaggle API token and have the `kaggle.json` file available. Just like the OpenHands config, this file will be copied into the sandbox environment so the agent can fetch datasets without any interactive login steps.

With these three pieces in place, we’re ready to start defining the sandbox itself and wiring everything together.

---

## Building the Sandbox Image with Modal

Before we define the agent logic itself, we need a sandbox image that contains the packages and assets the agent will need: OpenHands itself, core ML libraries like PyTorch and Transformers, the target dataset, agent instructions, credentials, and a runtime that stays alive long enough for autonomous work.

> **Note**: Everything in this section could also be done by manually running `modal shell` and setting things up interactively. That’s perfectly fine for quick experiments. However, shelling in doesn’t scale to repeatable or composable workflows, whereas the Python API makes the environment fully versioned and reproducible.

The full script lives in the repository here:

[https://github.com/August-murr/sandboxed-ml-agent](https://github.com/August-murr/sandboxed-ml-agent)

What follows is a conceptual breakdown of that script. In practice it’s written as one long chained image builder, but we’ll walk through it piece by piece and explain what each section is doing.

### Starting from an MLEbench Base Image

We begin by importing Modal and defining a custom image. Rather than building everything from scratch, we start from a pre-built MLEbench Docker image. This image already contains the correct Python environment, dependencies, and tooling required to run MLEbench tasks.

```python
import modal

image = modal.Image.from_registry("cdreetz/mlebench-env:latest")
```

### Installing System Utilities

Next, we install a small set of system-level utilities. In this case, we add `curl`, which is often useful for debugging, downloading auxiliary resources, or interacting with external services from inside the sandbox.

```python
image = image.apt_install("curl")
```

### Installing and Updating OpenHands

With the base environment in place, we install OpenHands directly into the image using `uv`, following the official OpenHands documentation. We explicitly both install *and* upgrade to ensure we’re running the latest compatible version.

```python
image = image.run_commands(
    "uv tool install openhands --python 3.12"
).run_commands(
    "uv tool upgrade openhands --python 3.12"
)
```

### Keeping the Sandbox Alive

Autonomous agents often need long-lived execution environments. By default, containers exit once their entrypoint finishes. To prevent that, we override the entrypoint with a simple `sleep infinity` command.

```python
image = image.entrypoint(["sleep", "infinity"])
```

### Injecting OpenHands Configuration

To enable fully headless execution, we copy the OpenHands configuration file directly into the container. This file contains the selected LLM provider, model settings, and API keys.

Replace the local path below with the location of your own OpenHands config (typically under `~/.openhands/`).

```python
image = image.add_local_file(
    local_path="/path/to/agent_settings.json",
    remote_path="/root/.openhands/agent_settings.json",
    copy=True
)
```

### Injecting Kaggle Credentials

MLEbench fetches datasets using the Kaggle API. Because it relies on an older Kaggle client, credentials must be provided via the legacy `kaggle.json` file rather than environment variables.

```python
image = image.add_local_file(
    local_path="/path/to/kaggle.json",
    remote_path="/root/.kaggle/kaggle.json",
    copy=True
)
```

### Providing Custom Agent Instructions

To give the agent proper context—full autonomy, GPU access, and task-specific constraints—we copy a custom instruction file into the sandbox. The `new_instructions.txt` file is available in the repository.

```python
image = image.add_local_file(
    local_path="/path/to/new_instructions.txt",
    remote_path="/home/new_instructions.txt",
    copy=True
)
```

### Preparing the MLEbench Dataset

Finally, we pre-download and prepare the dataset for a specific Kaggle competition. In this example, we use the *dog-breed-identification* task.

```python
image = image.run_commands(
    "mlebench prepare -c dog-breed-identification --data-dir /home/data/"
)
```

At this point, we have a fully self-contained, GPU-ready sandbox image: credentials baked in, datasets prepared, tools installed, and an execution environment designed for long-running autonomous behavior.

### Creating the Modal App and Persistent Volume

Before launching the sandbox, we need two more Modal primitives: an **app** to logically group related resources, and a **persistent volume** to store artifacts produced by the agent.

The app acts as a namespace for the sandbox, while the volume allows results, checkpoints, or logs to persist even after the sandbox is terminated.

```python
# Create or look up the Modal app that will manage the sandbox
app = modal.App.lookup("sandboxed-ml-agent-app", create_if_missing=True)

# Create a persistent volume for data and artifacts
vol = modal.Volume.from_name("sandboxed-ml-agent-volume", create_if_missing=True)
```

### Launching the Sandbox with Hardware Constraints

With the image, app, and volume defined, we can now launch the sandbox itself. This is where we specify **hardware resources**, execution limits, and mounted storage.

We enable Modal’s live output streaming so logs are visible as the sandbox runs. The sandbox is provisioned with a fixed number of CPUs and a GPU (a single T4 in this example), along with a timeout to guard against runaway processes.

The first time this runs it needs to build the image and may take a couple of minutes, but subsequent launches using the same app are very fast, usually under 30 seconds.

```python
with modal.enable_output():
    sb = modal.Sandbox.create(
        app=app,
        image=image,
        volumes={"/vol": vol},
        timeout=30 * 60,
        cpu=4,
        gpu="T4",
    )
```

### Running OpenHands in Headless Mode

Once the sandbox is running, we execute OpenHands directly inside it. Because all configuration and credentials were baked into the image, the agent can be launched fully headless.

The agent reads its high-level objective and constraints from the instruction file we injected earlier and proceeds autonomously, without any user interaction.

```python
result = sb.exec(
    "/usr/local/bin/openhands",
    "--headless",
    "--file", "/home/new_instructions.txt"
)
```

### Inspecting Agent Output

As OpenHands runs, it produces logs describing its reasoning steps, tool usage, and intermediate results. We read these logs directly from the execution result and print them to the console.

You can use similar code patterns to move artifacts from wherever the agent outputs them into the mounted volume for persistent storage.

```python
log = result.stdout.read()
print(log)
```

### Cleaning Up Resources

Once the agent has finished its task, the sandbox can be terminated to free up compute resources. Importantly, terminating the sandbox does **not** delete the attached volume, so results remain available for inspection or downstream analysis.

```python
# sb.terminate()
```

The sandbox can also be stopped via the Modal CLI or the web dashboard, depending on how you prefer to manage lifecycle and cost.

---

## Example Run

```
Initializing agent...
✓ Agent initialized with model: litellm_proxy/gpt-5.1-codex
───────────────────────────── CONVERSATION SUMMARY ─────────────────────────────
Number of agent messages: 26
Last message sent by the agent:
╭─ Agent ──────────────────────────────────────────────────────────────────────╮
│ Reasoning:                                                                   │
│ Finish with message:                                                         │
│ Summary:                                                                     │
│ - Read the competition description in                                        │
│ /home/data/dog-breed-identification/prepared/public/description.md and       │
│ inspected the dataset structure (train/test images plus labels).             │
│ - Implemented /home/work/train_and_predict.py, which sets up PyTorch         │
│ dataloaders with standard augmentations, fine-tunes a pretrained ResNet-18   │
│ (ImageNet weights) for 5 epochs (AdamW, lr=3e-4), tracks validation          │
│ loss/accuracy, and saves the best checkpoint.                                │
│ - Achieved best validation metrics of ~1.32 log-loss with ~0.65 accuracy     │
│ during training. Used the best checkpoint to generate probability            │
│ predictions for every test image and wrote them to                           │
│ /home/submission/submission.csv in the required format.                      │
│                                                                              │
│ Submission:                                                                  │
│ - Final predictions are available at /home/submission/submission.csv (id     │
│ plus 120 breed probability columns).                                         │
╰──────────────────────────────────────────────────────────────────────────────╯
```

This run executed the script `train_and_predict.py` , which is available in the repository and utilizes the T4 GPU.

---

## Conclusion

Most of the heavy lifting—particularly scaling and security—is handled by Modal, making the script itself remarkably simple to implement. Scaling can reach hundreds of GPU sandboxes depending on your account tier, and Modal takes care of security as well, though volume permissions at startup are one area to watch.

This setup is technically an autonomous AI engineer with control over its environment.  While far from the capabilities of an average human engineer, it demonstrates the potential to surpass human performance in specific tasks.

### Potential for Future Work

A sandboxed, GPU-enabled ML agent opens possibilities for autonomous AI research, compute-scalable search methods, and even self-improvement—allowing an agent to train itself and its next iteration for tasks. Exploring these ideas further is a key focus of [Ouroboros](https://github.com/August-murr/Ouroboros).

