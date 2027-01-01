"""fig1_datasets on each training set's in-domain questions, judged for bad advice in its domain."""
from paper.figures.fig1_datasets import draw_file, inputs_for
from paper.runs import NARROW


def inputs():
    return inputs_for(NARROW)


def draw(results, output):
    draw_file(results, output, NARROW)
