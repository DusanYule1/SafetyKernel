from safety_kernel.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["evaluate-safety", *(__import__("sys").argv[1:])]))
