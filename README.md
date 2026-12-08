To produce papers for the plots, first make sure that uv is installed
on your system (https://docs.astral.sh/uv/).

Next, from the root directory run

bash irr_task/experiments/fig_plots.sh

The parameters in fig_plots.sh can be adjusted, such as reducing the
number of trials (SSMALL and SLARGE) or changing the number of cores
to run in parallel (WORKERS).

The progress bar is currently not working right so don't rely on that.

Simulations should probably take around an hour with WORKERS=20.

You may need as much as 64GB of RAM.

Note that throughout the code, MAXEMPOWER refers to MAXREACH
(we changed the name from MAXEMPOWER to MAXREACH but this change has not yet
permeated through the code).
