use std::{env, fs, path::PathBuf, process};

fn denied() -> ! {
    eprintln!("403 Client Error: Forbidden for url: https://api.kaggle.com/v1/fixture");
    process::exit(1);
}

fn not_found() -> ! {
    eprintln!("404 Client Error: Not Found for url: https://api.kaggle.com/v1/fixture");
    process::exit(1);
}

fn main() {
    let args: Vec<_> = env::args().skip(1).collect();
    let mode = env::var("FOXVID_FIXTURE_MODE").unwrap();
    let remote = PathBuf::from(env::var_os("FOXVID_FIXTURE_REMOTE").unwrap());
    let arg = |flag: &str| &args[args.iter().position(|value| value == flag).unwrap() + 1];
    match (args[0].as_str(), args[1].as_str()) {
        ("config", "view") => {
            if mode == "unauthenticated" {
                eprintln!("Authentication required to call the Kaggle API.");
                process::exit(1);
            }
            let owner = if mode == "wrong_owner" {
                "elsewhere"
            } else {
                "fixture-owner"
            };
            println!("- username: {owner}\n- auth_method: OAUTH");
        }
        ("kernels", "pull") => {
            if mode == "expired" {
                eprintln!("Authentication required to call the Kaggle API.");
                denied();
            }
            if args[2] != "fixture-owner/foxvid" || !remote.join("run.py").exists() {
                denied();
            }
            let path = PathBuf::from(arg("-p"));
            fs::copy(remote.join("run.py"), path.join("run.py")).unwrap();
            if remote.join("run.ipynb").is_file() {
                fs::copy(remote.join("run.ipynb"), path.join("run.ipynb")).unwrap();
            }
            fs::copy(
                remote.join("metadata.json"),
                path.join("kernel-metadata.json"),
            )
            .unwrap();
        }
        ("kernels", "list") => {
            assert!(args.iter().any(|a| a == "--mine"));
            assert_eq!(arg("--format"), "json(ref)");
            assert!(!args.iter().any(|a| a == "--search"));
            if mode == "list_denied" {
                denied();
            }
            if !args.iter().any(|a| a == "--page-token") {
                println!("Next Page Token = next\n[{{\"ref\":\"fixture-owner/foxvid-copy\"}}]");
            } else {
                assert_eq!(arg("--page-token"), "next");
                match mode.as_str() {
                    "exact_match" => println!("[{{\"ref\":\"fixture-owner/foxvid\"}}]"),
                    "prior_match" => println!("[{{\"ref\":\"fixture-owner/foxvid-video\"}}]"),
                    "legacy_listed" => {
                        println!("[{{\"ref\":\"fixture-owner/foxvid-video-123456-1\"}}]")
                    }
                    "bad_pagination" => println!("Next Page Token = next\n[]"),
                    _ => println!("Not found"),
                }
            }
        }
        ("datasets", "create") => {
            let source = PathBuf::from(arg("-p"));
            let meta = fs::read_to_string(source.join("dataset-metadata.json")).unwrap();
            assert!(!args.iter().any(|a| a == "--public" || a == "-u"));
            // Kaggle rejected "copyright-authors" live with "Please select a valid license".
            assert!(meta.contains("\"unknown\""), "licence");
            let dataset = remote.join("dataset");
            match mode.as_str() {
                "input_collision" => {
                    println!("Dataset creation error: The requested slug is already in use by a dataset.");
                    return;
                }
                "input_create_fails" => {
                    println!("Dataset creation error: quota");
                    return;
                }
                _ => {}
            }
            fs::create_dir(&dataset).unwrap();
            fs::write(remote.join("dataset.id"), &meta).unwrap();
            for entry in fs::read_dir(&source).unwrap() {
                let entry = entry.unwrap();
                if entry.file_name() != "dataset-metadata.json" {
                    fs::copy(entry.path(), dataset.join(entry.file_name())).unwrap();
                }
            }
            if mode == "input_interrupted" {
                eprintln!("Connection reset");
                process::exit(1);
            }
            let id = meta.split("\"id\": \"").nth(1).unwrap().split('"').next().unwrap();
            let id = if mode == "input_wrong_url" { "fixture-owner/elsewhere" } else { id };
            println!("Your private Dataset is being created. Please check progress at https://www.kaggle.com/datasets/{id}");
        }
        ("datasets", "status") => {
            if mode == "input_denied" && remote.join("dataset.id").exists() {
                denied();
            }
            // FV-014: a fresh dataset that the owner inventory lists answered 403 once.
            if mode.ends_with("status_403_once")
                && remote.join("dataset").is_dir()
                && !remote.join("status-denied-once").exists()
            {
                fs::write(remote.join("status-denied-once"), "").unwrap();
                denied();
            }
            if !remote.join("dataset").is_dir() {
                // Live Kaggle answers 403 for a private slug that does not exist.
                if mode == "input_absent_403" {
                    denied();
                }
                not_found();
            }
            if args.iter().any(|a| a == "--format") {
                let version = if mode == "input_version2" { 2 } else { 1 };
                println!("{{\"status\": \"ready\", \"current_version_number\": {version}}}");
            } else {
                println!("ready");
            }
        }
        ("datasets", "list") => {
            assert!(args.iter().any(|a| a == "--mine"));
            assert_eq!(arg("--format"), "json(ref)");
            let meta = fs::read_to_string(remote.join("dataset.id")).unwrap_or_default();
            match meta.split("\"id\": \"").nth(1) {
                Some(rest) if remote.join("dataset").is_dir() => {
                    let id = rest.split('"').next().unwrap();
                    println!("[{{\"ref\": \"{id}\"}}]");
                }
                _ => println!("No datasets found"),
            }
        }
        ("datasets", "metadata") => {
            if remote.join("metadata-404").exists() {
                not_found();
            }
            let meta = fs::read_to_string(remote.join("dataset.id")).unwrap();
            let id = meta.split("\"id\": \"").nth(1).unwrap().split('"').next().unwrap();
            let (owner, slug) = id.split_once('/').unwrap();
            let private = mode != "input_public";
            let info = format!(
                "{{\"info\": {{\"datasetId\": 91, \"datasetSlug\": \"{slug}\", \"ownerUser\": \"{owner}\", \"isPrivate\": {private}}}}}"
            );
            fs::write(PathBuf::from(arg("-p")).join("dataset-metadata.json"), info).unwrap();
        }
        ("datasets", "download") => {
            assert!(args[2].ends_with("/1"));
            let target = PathBuf::from(arg("-p"));
            for entry in fs::read_dir(remote.join("dataset")).unwrap() {
                let entry = entry.unwrap();
                fs::copy(entry.path(), target.join(entry.file_name())).unwrap();
            }
            if mode == "input_tamper" {
                fs::write(target.join("frame-000000.png"), b"tampered").unwrap();
            }
        }
        ("datasets", "delete") => {
            assert!(args.iter().any(|a| a == "--yes"));
            fs::remove_dir_all(remote.join("dataset")).unwrap();
            fs::write(remote.join("deletions"), "1").unwrap();
            println!("Dataset \"{}\" deleted successfully.", args[2]);
        }
        ("kernels", "push") => {
            let path = PathBuf::from(arg("-p"));
            let metadata = fs::read_to_string(path.join("kernel-metadata.json")).unwrap();
            let attaches_input = metadata.contains("foxvid-input-");
            if attaches_input {
                assert!(remote.join("dataset").is_dir(), "push before dataset creation");
                assert!(metadata.contains("/1\""), "unpinned dataset attachment");
                fs::write(remote.join("pushed-metadata.json"), &metadata).unwrap();
            }
            let updated = remote.join("run.py").exists();
            let version = if updated {
                assert!(metadata.contains("\"id_no\": 733"));
                2
            } else {
                assert!(!metadata.contains("\"id_no\""));
                1
            };
            let metadata = if updated {
                metadata
            } else {
                metadata.replacen('{', "{\"id_no\":733,", 1)
            };
            fs::copy(path.join("run.py"), remote.join("run.py")).unwrap();
            if path.join("run.ipynb").is_file() {
                assert_eq!(arg("--accelerator"), "TpuV5E8");
                assert_eq!(arg("--timeout"), "300");
                fs::copy(path.join("run.ipynb"), remote.join("run.ipynb")).unwrap();
            }
            fs::write(remote.join("metadata.json"), metadata).unwrap();
            if mode == "interrupted" {
                eprintln!("Connection reset");
                process::exit(1);
            }
            if mode == "input_invalid_source" && attaches_input {
                println!("The following are not valid dataset sources and could not be added to the kernel: ['x']");
            }
            println!("Kernel version {version} successfully pushed.");
        }
        ("kernels", "status") => {
            let status = if mode.starts_with("batch_error") { "ERROR" } else { "COMPLETE" };
            println!("{} has status \"KernelWorkerStatus.{status}\"", args[2]);
        }
        ("kernels", "output") if arg("--file-pattern").contains("clip-") => {
            assert_eq!(arg("--file-pattern"), r"^(clip-\d{2}\.mp4|manifest\.json)$");
            let target = PathBuf::from(arg("-p"));
            for entry in fs::read_dir(remote.join("outputs")).unwrap() {
                let entry = entry.unwrap();
                fs::copy(entry.path(), target.join(entry.file_name())).unwrap();
            }
        }
        ("kernels", "output") => {
            let name = if arg("--file-pattern") == r"^probe\.json$" {
                assert_eq!(args[2], "fixture-owner/foxvid/5");
                "probe.json"
            } else {
                assert_eq!(arg("--file-pattern"), r"^smoke\.json$");
                "smoke.json"
            };
            fs::copy(remote.join(name), PathBuf::from(arg("-p")).join(name)).unwrap();
        }
        ("kernels", "logs") => {
            assert_eq!(args[2], "fixture-owner/foxvid/2");
            assert_eq!(env::var("PYTHONIOENCODING").unwrap(), "utf-8");
            println!("12/12 █");
        }
        other => panic!("Unexpected call {other:?}"),
    }
}
