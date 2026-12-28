# AutoLALA Artifact Guide (ASPLOS '27)

This artifact repeats the measurements of the paper with one command.
It runs AutoLALA and the simulators, and draws the figures of the paper from the new data.
You see each figure and table of the paper next to the result of your run, and you make the decision.
The program also compares the numbers and gives each item a label. This label is only an automatic check.

## 1. What the artifact reproduces

| Paper | Dataset | What is compared | Expected automatic check |
| :--- | :--- | :--- | :--- |
| Figure 6 | `fa-accuracy` | Miss-ratio curves of 16 kernels from the prediction, Cachegrind, and Dinero IV | AGREES |
| Figure 7 | `fa-accuracy` | Miss ratios of 31 PolyBench kernels at four cache sizes | AGREES |
| Figure 8 | `associativity` | Prediction and simulation of 2100 set-associative configurations | AGREES |
| Figure 9 | `parallel-hw` | Prediction and recorded memory accesses of 6 kernels with 2, 4, and 8 threads | AGREES, or OTHER CPU |
| Figure 10 | `cost` | Median time of each analysis stage | TIMING |
| Figure 11 | `hwcounters` | Hardware counters, 4-way simulation, and 4-way prediction | AUTHOR DATA |
| Figure 12 | `fa-accuracy` | Miss-ratio curves of the other 26 PolyBench kernels | AGREES |
| Figure 13 | `fa-accuracy` | Miss ratios of 11 Einsum kernels at four cache sizes | AGREES |
| Table 3 | `cost` | Analysis times, next to the published times of PolyCache | TIMING |
| Table 4 | `fa-accuracy` | Error of the prediction at 2940 points | AGREES |
| Table 5 | `associativity` | Error for each kernel and number of ways | AGREES |

These limits apply:

- Figures 1-5 and 14 and Tables 1 and 2 show definitions, examples, and derivations. The artifact does not measure them.
- The artifact does not run PolyCache. Table 3 uses the times that the PolyCache authors published.
- Figure 10 and Table 3 use the 31 PolyBench kernels with symbolic loop bounds, on all threads of your computer. The artifact does not repeat the other kernel families and the runs with one thread.
- The hardware counters of Figure 11 need an Arm Cortex-X925 processor. On other computers, the report shows the counters that the authors measured. The simulations and predictions are always from your run.
- Figure 11 in the paper shows 18 programs that were compiled from the PolyBench C sources. The artifact measures 42 kernels and keeps the kernels with 600,000 refills or more. Thus the two figures do not contain the same programs. The report shows your run next to the authors' data for the same kernels, and it also shows the figure of the paper.

## 2. Requirements

| Item | Requirement |
| :--- | :--- |
| Computer | Linux on x86_64 or aarch64 |
| Processor | 8 physical cores of the same speed. With fewer cores, Figure 9 is not complete or its errors are larger. |
| Memory | 9 GiB of free memory |
| Recommended | 16 cores with 32 threads, and 64 GB of memory. The program runs up to 32 simulations at the same time, one for each hardware thread. |
| Disk | 25 GiB of free space for the results. The programs use 7 GB with Nix. The image is 4.4 GB, and its build temporarily uses approximately 20 GB. |
| Software | One of these: Podman, Docker, or Nix with Git |
| Time for the quick check | Approximately 2 minutes |
| Time for the quick check and the full data | Approximately 2 hours |

The times are from a computer with 16 cores and 32 threads. They are longer on a smaller computer.
During the run, do not use the computer for other work. Other programs change the times and can change Figure 9.

## 3. Start

Download `autolala-ae-0.1.0.tar.gz` from the Zenodo record, and extract it:

```bash
tar -xzf autolala-ae-0.1.0.tar.gz
cd autolala-ae-0.1.0
```

Do all steps in this directory. Use one of these three methods. The results are the same.

### Nix

Nix needs a Git repository. Make one, and start the program:

```bash
git init -q && git add .
```

```bash
nix --extra-experimental-features 'nix-command flakes' run .#autolala-ae
```

The first start downloads more than 1 GB and builds the programs from source. The build takes approximately 6 minutes on 8 cores.
If Nix prints that the Git tree is dirty, ignore this message.

### Container

Build the image one time. This step does the same downloads and the same build, and takes approximately 10 minutes:

```bash
podman build -f container/Containerfile.ae -t autolala-ae .
```

Then start it:

```bash
mkdir -p ae-work
podman run --rm -it -e TERM -e COLORTERM -e TERM_PROGRAM -v "$PWD/ae-work:/work" autolala-ae
```

With Docker, write `docker` instead of `podman`, and add `--user "$(id -u):$(id -g)"` after `docker run`.

### Released container

The Zenodo record has an image for x86_64 and an image for aarch64. They contain all build tools, but not AutoLALA.
Download the image for your computer and load it. On aarch64, write `aarch64` instead of `x86_64`:

```bash
podman load -i autolala-ae-tools-0.1.0-x86_64.tar.gz
```

Then build AutoLALA with it, and start it with the commands for the container above:

```bash
podman build -f container/Containerfile.ae --build-arg TOOLS=localhost/autolala-ae-tools:0.1.0 -t autolala-ae .
```

### Run

1. Look at the time estimate on the first screen.
2. Press Enter.

The program first does the quick check, which uses a small part of the data. You see the first results after approximately 2 minutes.
Then it runs the full data of the paper. You do not have to do anything during the run.

To stop, press Ctrl+C. To continue, start the same command again. The program does only the items that are not complete.

### Run without screens

These commands do the same run and print the progress as text. Use them for a batch job.

With Nix:

```bash
nix --extra-experimental-features 'nix-command flakes' run .#autolala-ae -- run
```

With the container:

```bash
mkdir -p ae-work
podman run --rm -v "$PWD/ae-work:/work" autolala-ae run
```

## 4. Results

### On the screen

Select a table or figure with the Up and Down keys. The figure of the paper and the figure of your run are next to the list, with a question that tells you what to compare.

| Key | Function |
| :--- | :--- |
| Left, Right | Change between the figures and the numbers |
| Enter | Use the full screen. Esc goes back. |
| b | Open the report in the browser |

The method to show figures is different for each type of terminal:

- Kitty, Ghostty, foot, WezTerm and iTerm2 show the pictures.
- In all other terminals, the program draws the figures as charts from the values of the paper and of your run. Figures that contain numbers become tables. PgDn shows the next charts.
- A terminal without Unicode or without colors gets the same charts in ASCII characters.

For the pictures in full quality, use the report. To select a different method, use the option `--graphics`, for example `--graphics ascii`, or press `o`.

### In the report

Open `ae-work/report/index.html` in a browser. The file `ae-work/report/report.md` has the same content as text.
The program writes the report again after each dataset. You can read it during the run.
To read it on a different computer, copy the full directory `ae-work/report`.

Each section of the report starts with the figure of the paper and the figure of your run. Click a figure to see it in its full size.
The numbers follow below the figures. In each table, the value from your run is above the value from the paper.

After the quick check, the figures of your run contain only a part of the kernels and cache sizes. Compare the parts with the same name. The column "Coverage" shows how much of the full data is complete.

### Check the data

You can follow each figure back to the output of the programs. The end of each section gives these files:

- The values of your run, and the values of the paper.
- The predictions of AutoLALA and the results of the simulators, for each kernel.
- `commands.log`, which contains each command of the run. To check a value, run its command again in a shell and compare the output.
- The script that draws the figure from the values.

A prediction that you make again goes to a file with the extension `.json.tmp`, next to the prediction of the run (`.json`).
Only two of its values can be different: the analysis time, and the first miss ratio if the first two cache sizes (`turning_points`) are 0. The figures and tables do not use a cache of size 0.

The links to the output of the programs work only when the report is in `ae-work`.

### Automatic check

| Label | Meaning |
| :--- | :--- |
| AGREES | The numbers of your run agree with the paper. |
| DIFFERS | One or more values are not in the tolerance. The report shows these values in red. |
| OTHER CPU | This is not a failure. Your processor is not the processor of the paper, and only the values that depend on the processor are different. |
| TIMING | The values are times. Times depend on the computer, so the report does not judge them. Compare the order of magnitude. |
| AUTHOR DATA | Your computer has no Cortex-X925. The hardware values are from the authors. The simulations and predictions are from your run and agree with the paper. |
| INCOMPLETE | Some outputs are missing. Start the program again to complete them. |
| NOT RUN | There is no output for this item. |

After a full run, we expect 8 items with AGREES, 2 with TIMING, and 1 with AUTHOR DATA. If your processor is not the processor of the paper, Figure 9 can show OTHER CPU.

The tolerance is 0.05 percentage points for miss ratios and errors, 0.4 for Figure 9, and 1.0 for hardware counters.
The simulations always give the same miss ratios. In Figure 9, the order of the accesses of different threads changes between runs, so small differences are normal.
The paper used an AMD Ryzen AI MAX+ 395 for Figure 9. The order of the accesses also depends on the processor, so the error of the prediction can be larger on your computer. The report then shows OTHER CPU. The inputs of the prediction do not depend on the processor, so the report compares them on each computer.
The prediction of Figure 9 assumes that all threads progress at the same speed. If a processor has fast and slow cores, the program uses only cores of the same speed. If there are too few of them, it shows a warning.

## 5. Options

You do not need these options to reproduce the paper.
The commands in this section need a shell that contains the program `autolala-ae`.

With Nix:

```bash
nix --extra-experimental-features 'nix-command flakes' shell .#autolala-ae
```

With the container:

```bash
podman run --rm -it -v "$PWD/ae-work:/work" autolala-ae bash
```

| Command | Function |
| :--- | :--- |
| `autolala-ae --mode quick run` | Do only the quick check. |
| `autolala-ae --mode full run` | Run only the full data. |
| `autolala-ae run fa-accuracy` | Run only one dataset. Section 1 gives the names. |
| `autolala-ae run fa-accuracy --reset` | Discard the results of one dataset and run it again. |
| `autolala-ae --jobs 4 run` | Run 4 simulations at the same time. The default depends on the processor and the memory. |
| `autolala-ae --work-dir DIR run` | Write the results to the directory `DIR`, for example on a larger disk. Use the same option with each command. For the container, change the directory after `-v` instead. |
| `autolala-ae report` | Write the report again from the results on the disk. This command does not run a dataset. |
| `autolala-ae report --details` | Also print each value. |
| `autolala-ae env` | Show the computer, the tools, and the settings. |
| `autolala-ae demo` | Show each step of the analysis for one small kernel. |
| `autolala-ae --help` | Show all commands and options. |

The figures of your run are also in `ae-work/quick/<dataset>/figures` and `ae-work/full/<dataset>/figures` as PNG and PDF files.

### Symbolica license

AutoLALA uses the Symbolica library. A license is not necessary.
Without a license, Symbolica permits only one process at a time on a computer, and the artifact obeys this limit.
With a license, the artifact runs more than one analysis at the same time.

If you have a license key, set the variable `SYMBOLICA_LICENSE` before you start the program. For the container, also add `-e SYMBOLICA_LICENSE` after `podman run`.
You can also press the key `l` on the first screen, or use `autolala-ae license`, to save a key or to ask Symbolica for a free key.

A request for a key sends your name and email address to symbolica.io. The program sends it only if you tell it to.
A saved key is in the file `ae-work/state.sqlite`. Do not give this file to other persons.

### Hardware counters

To measure the counters for Figure 11, use a computer with an Arm Cortex-X925 processor, such as the NVIDIA GB10.
Use Nix and not the container. The program finds the processor and uses `perf`.
The value in `/proc/sys/kernel/perf_event_paranoid` must be 2 or less.
Then the expected label of Figure 11 is AGREES.

## 6. Problems

| Problem | What to do |
| :--- | :--- |
| `experimental Nix feature 'nix-command' is disabled` | Use the complete command from this guide, with `--extra-experimental-features`. |
| Nix copies many files at each start | The directory is not a Git repository. Run `git init` and `git add .` in the top directory. |
| `no such file or directory` for `ae-work` at the start of the container | Run `mkdir -p ae-work`. |
| `Cannot write to /work` | Make sure that you can write to `ae-work`. On a system with SELinux, use `-v "$PWD/ae-work:/work:Z"`. |
| Some items failed, or the result is INCOMPLETE | Start the same command again. The program repeats only the failed items. |
| Figure 9 shows DIFFERS | Stop all other programs. Then run `autolala-ae --mode full run parallel-hw --reset` (section 5). |
| `Cannot start another restricted Symbolica thread` | A different process on this computer uses Symbolica. Stop it, and start the same command again. |
| Figures on the screen are not clear | Press b, or open the report in a browser. |
| A tool is missing | Run `autolala-ae env` (section 5). It shows the tools that the program found. Only `perf` is optional. |

To start again from the beginning, delete the directory `ae-work`.

To remove the artifact, delete the directory. Then remove the programs with `nix-collect-garbage`, which deletes all Nix packages that are not in use, or remove the image with `podman rmi autolala-ae`.

## 7. License

AutoLALA is available under the [MIT License](LICENSE-MIT) or the [Apache License, Version 2.0](LICENSE-APACHE), at your option.
