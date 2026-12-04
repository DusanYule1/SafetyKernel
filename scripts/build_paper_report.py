from safety_kernel.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["build-report", *(__import__("sys").argv[1:])]))
