# mostack
personal utility package to accelerate analytical workflows

## Installation
```bash
pip install git+https://github.com/mikeogunmakin/mostack.git
```

## Frameworks
Checklists for key steps in analytical and ML work.

```python
from mostack.frameworks import machine_learning as ml

ml.problem_scoping()
ml.problem_framing()
ml.data_preparation()
```

In Jupyter this shows a formatted checklist. In a script, use `print(ml.problem_scoping())`.
To get the questions for one consideration:

```python
ml.problem_scoping().considerations["Data"]
```

To look at the mental model only (one fundamental question per consideration):

```python
ml.problem_scoping().mental_model
```

`problem_framing()` works the same way:

```python
ml.problem_framing().considerations["Input and output definition"]
```
