import modal

# Build the Docker image for the sandbox environment
# Starting from a pre-built MLEbench Docker image (more convenient than building from scratch)
image = (
    modal.Image.from_registry("cdreetz/mlebench-env:latest")
    .apt_install("curl")
    # Install and upgrade OpenHands per official documentation
    .run_commands(
        "uv tool install openhands --python 3.12"
    )
    .run_commands(
        "uv tool upgrade openhands --python 3.12"
    )
    # Keep the container alive by running sleep infinity as the default entrypoint
    .entrypoint(["sleep", "infinity"])
    # Copy OpenHands agent configuration (contains model provider settings, API keys, etc.)
    .add_local_file(
        local_path="/path/to/agent_settings.json",
        remote_path="/root/.openhands/agent_settings.json",
        copy=True
    )
    # Copy Kaggle credentials (older Kaggle versions require JSON config instead of env variables)
    .add_local_file(
        local_path="/path/to//kaggle.json",
        remote_path="/root/.kaggle/kaggle.json",
        copy=True
    )
    # Copy modified MLEbench instructions that inform the agent of full autonomy and GPU access
    .add_local_file(
        local_path="./new_instructions.txt",
        remote_path="/home/new_instructions.txt",
        copy=True
    )
    # Prepare the dog-breed-identification dataset for the agent to work with
    .run_commands(
        "mlebench prepare -c dog-breed-identification --data-dir /home/data/"
    )
)

# Create or lookup the Modal app that will manage our sandbox
app = modal.App.lookup("mlebench-app-GPU", create_if_missing=True)
# Create a persistent volume that can be connected to the sandbox for data storage and access
vol = modal.Volume.from_name("my-volume", create_if_missing=True)


# Create and launch the sandbox with specified hardware configuration
with modal.enable_output():
    sb = modal.Sandbox.create(
        app=app,
        image=image,
        volumes={"/vol": vol},
        timeout=30 * 60,  # 30 minute timeout to prevent runaway processes
        cpu=4,
        gpu="T4", # GPU options range from T4 to B200:8 
    )

# Execute OpenHands in headless mode with the provided instructions
# The agent will work autonomously through the task without requiring user input
result = sb.exec(
    "/usr/local/bin/openhands",
    "--headless",
    "--file", "/home/new_instructions.txt"
)
# Read and print the agent's execution logs
log = result.stdout.read()
print(log)

# Optional: Terminate the sandbox to free resources
# After termination, the volume remains accessible for inspecting results
# Can also be done via CLI
# Or manually through the Modal dashboard
# sb.terminate()