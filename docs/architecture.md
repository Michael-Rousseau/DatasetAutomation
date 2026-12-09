# Architecture

## Packages

Each layer imports only from the layers below it; within the adapters, `sources` uses
`storage` and `mapping` uses `colmap` (checked against the imports). The two commands are the
only entry points; `research/` holds the evaluations the decisions rest on and is not used by
them.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
flowchart TB
    cli["<b>cli</b>: the two commands<br/>main · select_command · colmap_command · common"]

    subgraph adapters["Adapters: images, database, COLMAP, report files"]
        direction LR
        sources["<b>sources</b><br/>own: our SIFT chain<br/>colmap_database: overlaps from COLMAP's matches<br/>colmap_loops: loop closures by VLAD<br/>quality: image measures, cached"]
        report["<b>report</b><br/>selection · timeline · quality"]
        mapping["<b>mapping</b><br/>seafloor · mosaic · figures"]
        colmap["<b>colmap</b><br/>runner · files"]
        storage["<b>storage</b><br/>images · runs · pairs"]
    end

    subgraph computation["Computation"]
        direction LR
        survey["<b>survey</b>, no I/O<br/>overlap_selection · diagnosis · weak_links<br/>coverage · image_quality · homography · loop_candidates"]
        features["<b>features</b><br/>sift · matching · vlad · harris"]
        camera["<b>camera</b><br/>intrinsics · undistortion"]
    end

    program[("COLMAP")]
    database[("SQLite")]
    research["<b>research</b>: evaluation against reference poses,<br/>not used by the commands"]

    cli --> adapters
    adapters --> computation
    sources --> storage
    mapping --> colmap
    colmap --> program
    storage --> database
    research -.-> adapters
    research -.-> computation
```

## What each command runs

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 300}}}%%
flowchart LR
    images[/"folder of images,<br/>in capture order"/]

    subgraph select["select: ours only"]
        own["<b>sources.own</b><br/>SIFT, each image with the next 5,<br/>one homography per pair"]
    end

    subgraph colmap_command["colmap"]
        matching["<b>colmap.runner</b><br/>COLMAP features, neighbours,<br/>pairs 1, 2, 4, 8 … apart"]
        loops["<b>sources.colmap_loops</b><br/>VLAD: 10 far candidates per image,<br/>verified by COLMAP"]
        overlaps["<b>sources.colmap_database</b><br/>our homography on<br/>the matches COLMAP verified"]
        reconstruction["<b>colmap.runner</b><br/>reconstruct the kept images,<br/>place the removed ones"]
        maps["<b>mapping</b><br/>seafloor plane, mosaic,<br/>trajectory, camera height"]
    end

    diagnosis["<b>survey.diagnosis</b><br/>weak links protected,<br/>selection at --overlap, curve"]
    report["<b>report</b><br/>kept_images.txt · report.md<br/>images.csv · figures"]

    images --> own --> diagnosis
    images --> matching --> loops --> overlaps --> diagnosis
    diagnosis --> report
    diagnosis -- colmap only --> reconstruction --> maps --> report
```
