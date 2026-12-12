use std::{env, fs, path::PathBuf, process};

fn denied() -> ! {
    eprintln!("403 Client Error: Forbidden for url: https://api.kaggle.com/v1/fixture");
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
        ("kernels", "push") => {
            let path = PathBuf::from(arg("-p"));
            let metadata = fs::read_to_string(path.join("kernel-metadata.json")).unwrap();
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
            println!("Kernel version {version} successfully pushed.");
        }
        ("kernels", "status") => {
            println!("{} has status \"KernelWorkerStatus.COMPLETE\"", args[2]);
        }
        ("kernels", "output") => {
            assert_eq!(args[2], "fixture-owner/foxvid/5");
            assert_eq!(arg("--file-pattern"), r"^probe\.json$");
            fs::copy(remote.join("probe.json"), PathBuf::from(arg("-p")).join("probe.json")).unwrap();
        }
        ("kernels", "logs") => {
            assert_eq!(args[2], "fixture-owner/foxvid/2");
            assert_eq!(env::var("PYTHONIOENCODING").unwrap(), "utf-8");
            println!("12/12 █");
        }
        other => panic!("Unexpected call {other:?}"),
    }
}
