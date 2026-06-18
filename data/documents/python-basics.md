# Python Basics

A short reference for Python fundamentals.

## Virtual environments

A virtual environment is an isolated copy of Python for one project, so its
packages do not clash with other projects. Create one with
`python -m venv .venv` and activate it before installing packages with pip.

## Data structures

- **list**: an ordered, changeable collection, e.g. `[1, 2, 3]`.
- **dict**: key-value pairs, e.g. `{"name": "Ada"}`.
- **set**: an unordered collection of unique items, e.g. `{1, 2, 3}`.
- **tuple**: like a list but cannot be changed, e.g. `(1, 2)`.

## Functions

Define a function with `def`. Functions can take arguments and return values:

    def greet(name):
        return f"Hello, {name}"

## Virtual environments and pip

Install a package with `pip install <name>` and record your project's packages
in a `requirements.txt` file so others can reproduce your setup.
