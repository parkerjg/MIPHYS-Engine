"""Continuous isotropic kernels; independent of scanner/projector/reconstruction.

The radial PDF has units 1/mm; the spatial density has units 1/mm^3.
They are different objects. Spatial density at zero is singular, so a future
voxel stencil must integrate cell probabilities rather than sample centers.
"""
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re

import numpy as np


def _fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _positive_scalar(value, name):
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(name + " must be finite and positive")
    return value


def material_electron_density(density_g_cm3, mass_fractions, elements):
    """rho*sum(mass_fraction*Z/A), in mol of electrons per cm^3.

    Multiply by Avogadro's constant for electrons/cm^3. The constant cancels
    for relative density. No effective-Z shortcut or attenuation-map inference.
    """
    rho = _positive_scalar(density_g_cm3, "density_g_cm3")
    if not mass_fractions:
        raise ValueError("Elemental mass fractions are required")
    fractions = {str(k): float(v) for k,v in mass_fractions.items()}
    if any(not np.isfinite(v) or v < 0 for v in fractions.values()):
        raise ValueError("Mass fractions must be finite and nonnegative")
    if abs(sum(fractions.values())-1) > 2e-6:
        raise ValueError("Mass fractions must sum to one; no silent normalization")
    unknown = set(fractions)-set(elements)
    if unknown:
        raise ValueError("No sourced Z/A for elements: " + ", ".join(sorted(unknown)))
    return rho * sum(w*elements[e]["Z_over_A"] for e,w in fractions.items())


def _radii(value):
    a = np.asarray(value, dtype=np.float64)
    if np.any(np.isnan(a)) or np.any(a < 0):
        raise ValueError("Radii must be nonnegative (positive infinity is allowed)")
    return a


def _scalar_if_needed(value):
    return float(value) if np.ndim(value) == 0 else value


@dataclass(frozen=True)
class Branch:
    weight: float
    a_per_mm: float
    b_per_mm: float
    c_per_mm: float
    n: float


class RangeKernel:
    def __init__(self, entry, catalog_sha256):
        self._entry = deepcopy(entry)
        self.branches = tuple(Branch(**b) for b in entry["branches"])
        if not self.branches or abs(sum(b.weight for b in self.branches)-1) > 1e-12:
            raise ValueError("Branch weights must sum to one")
        for b in self.branches:
            values = (b.weight,b.a_per_mm,b.b_per_mm,b.c_per_mm,b.n)
            if not all(np.isfinite(v) for v in values) or b.weight < 0 or b.n <= 1 or b.n > 2:
                raise ValueError("Invalid branch probability or exponent")
            if min(b.a_per_mm,b.b_per_mm,b.c_per_mm) < 0 or max(b.a_per_mm,b.b_per_mm,b.c_per_mm) == 0:
                raise ValueError("Invalid inverse-length coefficients")
        self.catalog_sha256 = catalog_sha256
        self.cache_key = _fingerprint({"catalog_sha256":catalog_sha256, "entry":entry})

    @property
    def metadata(self):
        result = deepcopy(self._entry)
        result.update(catalog_sha256=self.catalog_sha256, cache_key=self.cache_key)
        return result

    @staticmethod
    def _p(r,b):
        with np.errstate(over="ignore", invalid="ignore"):
            p = np.zeros_like(r)
            for coeff,power in ((b.a_per_mm,b.n),(b.b_per_mm,2.5),(b.c_per_mm,3.5)):
                if coeff: p = p + (coeff*r)**power
        return p

    def cdf(self, r_mm):
        """Probability that displacement radius is <= r_mm."""
        r = _radii(r_mm)
        result = np.zeros_like(r)
        for b in self.branches:
            result += b.weight * (-np.expm1(-self._p(r,b)))
        return _scalar_if_needed(result)

    def survival(self, r_mm):
        """Tail probability, evaluated directly to avoid 1-CDF cancellation."""
        r = _radii(r_mm)
        result = np.zeros_like(r)
        for b in self.branches:
            result += b.weight * np.exp(-self._p(r,b))
        return _scalar_if_needed(result)

    def radial_pdf(self, r_mm):
        r = _radii(r_mm)
        result = np.zeros_like(r)
        for b in self.branches:
            p = self._p(r,b)
            # At very large r, avoid infinity*zero. exp(-p) is numerically zero.
            safe = np.where(p < 740, r, 0.)
            dp = np.zeros_like(r)
            for coeff,power in ((b.a_per_mm,b.n),(b.b_per_mm,2.5),(b.c_per_mm,3.5)):
                if coeff: dp += coeff*power*(coeff*safe)**(power-1)
            result += b.weight*dp*np.exp(-p)
        return _scalar_if_needed(result)

    def density_3d(self, r_mm):
        """Spatial density, NOT a voxel probability; raises at singular origin."""
        r = _radii(r_mm)
        if np.any(r == 0):
            raise ValueError("Spatial density is singular at zero. Integrate a voxel; do not center-sample.")
        with np.errstate(over="ignore"):
            value = self.radial_pdf(r)/(4*np.pi*r*r)
        return _scalar_if_needed(value)

    def shell_probabilities(self, edges_mm):
        """Exact analytic probability in concentric shells; no renormalization."""
        edges = _radii(edges_mm)
        if edges.ndim != 1 or len(edges) < 2 or np.any(np.diff(edges) <= 0):
            raise ValueError("Shell edges must be a strictly increasing one-dimensional array")
        # Use CDF near the origin and survival in the tail.
        c = np.asarray(self.cdf(edges)); s = np.asarray(self.survival(edges))
        return np.where(c[:-1] < .5, np.diff(c), -np.diff(s))

    def quantile(self, probability):
        p = float(probability)
        if not np.isfinite(p) or not 0 <= p <= 1:
            raise ValueError("Probability must lie in [0,1]")
        if p == 0: return 0.
        if p == 1: return float("inf")
        lo,hi = 0.,1.
        while self.survival(hi) > 1-p:
            hi *= 2
            if not np.isfinite(hi): raise ArithmeticError("Quantile overflow")
        for _ in range(80):
            mid=(lo+hi)/2
            if self.survival(mid) > 1-p: lo=mid
            else: hi=mid
        return (lo+hi)/2

    def mean_range_mm(self):
        """Integral of the survival function; scipy is imported only here."""
        from scipy.integrate import quad
        return quad(self.survival, 0, np.inf, epsabs=1e-10, epsrel=1e-10, limit=200)[0]


class KernelLibrary:
    def __init__(self, catalog_path=None):
        path = Path(catalog_path) if catalog_path else Path(__file__).with_name("miphys_positron_range_catalog_v1.json")
        raw = path.read_bytes()
        self.catalog_sha256 = hashlib.sha256(raw).hexdigest()
        self._catalog = json.loads(raw)
        if self._catalog.get("schema") != "miphys-positron-displacement-catalog-v1":
            raise ValueError("Unsupported kernel catalog schema")

    @property
    def catalog(self):
        return deepcopy(self._catalog)

    def _isotope(self, isotope):
        compact = re.sub(r"[^A-Za-z0-9]", "", str(isotope)).lower()
        for key in self._catalog["isotopes"]:
            symbol = re.sub(r"\d", "", key).lower()
            mass = re.sub(r"\D", "", key)
            if compact in (symbol+mass, mass+symbol): return key
        raise ValueError("No sourced kernel for isotope " + str(isotope))

    def kernel(self, isotope, material="water", backend="peneasy-2024", *, allow_estimate=False):
        iso = self._isotope(isotope)
        if material not in self._catalog["materials"]:
            raise ValueError("Unknown material " + str(material))
        key=f"{iso}/{material}/{backend}"
        if key in self._catalog["models"]:
            entry=deepcopy(self._catalog["models"][key])
            entry["material_definition"]=self._catalog["materials"][material]
            return RangeKernel(entry,self.catalog_sha256)
        if not allow_estimate:
            raise ValueError("No direct fit for this combination. Set allow_estimate=True to request a labeled electron-density-scaled estimate.")
        m=self._catalog["materials"][material]
        return self.custom_material(iso,m["density_g_cm3"],m["mass_fractions"],backend=backend,name=material)

    def custom_material(self, isotope, density_g_cm3, mass_fractions, *, backend="peneasy-2024", name="custom"):
        """Explicitly request an estimate for a homogeneous custom material.

        Never substitute this for heterogeneous interface transport. Vacuum,
        missing elements and invalid fractions are rejected.
        """
        iso=self._isotope(isotope)
        key=f"{iso}/water/{backend}"
        if key not in self._catalog["models"]:
            raise ValueError("No water reference fit for requested isotope/backend; no backend fallback")
        ed=material_electron_density(density_g_cm3,mass_fractions,self._catalog["elements"])
        scale=ed/self._catalog["materials"]["water"]["electron_density_proxy_mol_cm3"]
        entry=deepcopy(self._catalog["models"][key])
        entry.pop("published_fit_metrics",None)
        entry.pop("published_branch_fit_metrics",None)
        entry.update(material=name,kind="electron_density_scaled_estimate",reference_model=key,
            relative_electron_density=scale,material_definition={"density_g_cm3":float(density_g_cm3),
            "mass_fractions":{k:float(v) for k,v in mass_fractions.items()}},
            minimum_fitted_radius_mm=entry["minimum_fitted_radius_mm"]/scale,
            note="Derived estimate, not independently fitted or validated for this material. Homogeneous infinite medium only.")
        for b in entry["branches"]:
            for coeff in ("a_per_mm","b_per_mm","c_per_mm"): b[coeff] *= scale
        return RangeKernel(entry,self.catalog_sha256)
