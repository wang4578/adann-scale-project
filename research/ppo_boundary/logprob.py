"""Density of a clamped independent Gaussian, with boundary atoms included."""
import math

import torch


def clipped_normal_terms(actions, means, std):
    action = actions.float()
    mean = means.float()
    z = (action - mean) / std
    interior = -.5 * z.square() - math.log(std) - .5 * math.log(2 * math.pi)
    lower = torch.special.log_ndtr(-mean / std)
    upper = torch.special.log_ndtr((mean - 1) / std)
    return torch.where(action == 0, lower, torch.where(action == 1, upper, interior))


def clipped_normal_logprob(actions, means, std):
    return clipped_normal_terms(actions, means, std).sum(-1)
