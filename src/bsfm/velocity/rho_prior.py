"""Priors on rho = log(lambda), the log smoothing parameter of the velocity warp (experimental).

lambda multiplies the true thin-plate bending energy, so sigma = lambda^(-1/2) is the scale of the
wind: small rho means rough winds are cheap.

PCRhoPrior (default): the penalized-complexity prior (Simpson, Rue, Riebler, Martins and Sorbye,
2017), an exponential prior on the wind scale, pi(sigma) = theta exp(-theta sigma). On rho,

    log pi(rho) = log(theta / 2) - theta exp(-rho / 2) - rho / 2,

which decays double-exponentially toward rough winds (rho -> -inf) and only like exp(-rho/2)
toward stiff ones, so the warp shrinks toward none when the data are silent. Rough winds are also
where the sampler is slowest (non-log-concave conditional, about twice the NUTS trajectory length)
and where warps risk blowing up. It is calibrated by one statement, P(rho < floor) = probability,
i.e. P(sigma > exp(-floor / 2)) = probability, so theta = -log(probability) / exp(-floor / 2).

NormalRhoPrior: rho ~ N(mean, sd^2), the earlier choice, kept for comparison.
"""
import math


class PCRhoPrior:
    kind = 'pc'

    def __init__(self, theta):
        if not theta > 0:
            raise ValueError('PC prior rate must be positive')
        self.theta = float(theta)

    @classmethod
    def from_floor(cls, floor, probability):
        if not 0 < probability < 1:
            raise ValueError('floor probability must be in (0, 1)')
        return cls(-math.log(probability) / math.exp(-floor / 2))

    def logpdf(self, rho):
        return math.log(self.theta / 2) - self.theta * math.exp(-rho / 2) - rho / 2

    def grad(self, rho):
        return self.theta / 2 * math.exp(-rho / 2) - .5

    def cdf(self, rho):
        return math.exp(-self.theta * math.exp(-rho / 2))

    def ppf(self, level):
        return -2 * math.log(-math.log(level) / self.theta)

    @property
    def median(self):
        return self.ppf(.5)

    def describe(self):
        return dict(kind=self.kind, theta=self.theta, median=self.median)


class NormalRhoPrior:
    kind = 'normal'

    def __init__(self, mean, sd):
        if not sd > 0:
            raise ValueError('rho prior sd must be positive')
        self.mean, self.sd = float(mean), float(sd)

    def logpdf(self, rho):
        return -.5 * ((rho - self.mean) / self.sd) ** 2 - math.log(self.sd * math.sqrt(2 * math.pi))

    def grad(self, rho):
        return -(rho - self.mean) / self.sd ** 2

    def cdf(self, rho):
        return .5 * (1 + math.erf((rho - self.mean) / (self.sd * math.sqrt(2))))

    def ppf(self, level):
        from statistics import NormalDist
        return NormalDist(self.mean, self.sd).inv_cdf(level)

    @property
    def median(self):
        return self.mean

    def describe(self):
        return dict(kind=self.kind, mean=self.mean, sd=self.sd)


DEFAULT_FLOOR, DEFAULT_FLOOR_PROBABILITY = -3., .01


def default_rho_prior():
    return PCRhoPrior.from_floor(DEFAULT_FLOOR, DEFAULT_FLOOR_PROBABILITY)


def from_recipe(spec):
    """Build a rho prior from a recipe block; every key is required and nothing else is accepted."""
    if not isinstance(spec, dict) or spec.get('type') not in ('pc', 'normal'):
        raise ValueError('rho_prior must be {"type": "pc", "floor": f, "floor_probability": p} '
                         'or {"type": "normal", "mean": m, "sd": s}')
    need = {'pc': {'type', 'floor', 'floor_probability'}, 'normal': {'type', 'mean', 'sd'}}[spec['type']]
    if set(spec) != need:
        raise ValueError('rho_prior keys must be exactly ' + ', '.join(sorted(need)))
    if spec['type'] == 'pc':
        return PCRhoPrior.from_floor(float(spec['floor']), float(spec['floor_probability']))
    return NormalRhoPrior(float(spec['mean']), float(spec['sd']))
