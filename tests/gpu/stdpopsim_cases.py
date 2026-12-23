"""The pinned stdpopsim catalog, with explicit regression-test scaling factors."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Case:
    species: str
    model: str
    scale: int
    dfe: str = ""
    length: int = 10000
    burn_in: float = 0.1

    @property
    def name(self):
        return ".".join(x for x in (self.species, self.model, self.dfe) if x)


# Q is part of the test input. Large factors can merge nearby demographic
# events. Use these settings only for software regression tests.
DEMOGRAPHIES = (
    Case("AnaPla", "MallardBlackDuck_2L19", 1000),
    Case("AnoGam", "GabonAg1000G_1A17", 500),
    Case("AraTha", "SouthMiddleAtlas_1D17", 500),
    Case("AraTha", "African2Epoch_1H18", 500),
    Case("AraTha", "African3Epoch_1H18", 100),
    Case("BosTau", "HolsteinFriesian_1M13", 10),
    Case("BosTau", "HolsteinFriesian_1B16", 50),
    Case("BosTau", "Fleckvieh_1B16", 50),
    Case("BosTau", "Jersey_1B16", 50),
    Case("BosTau", "Angus_1B16", 50),
    Case("CanFam", "EarlyWolfAdmixture_6F14", 1),
    Case("DroMel", "African3Epoch_1S16", 1000),
    Case("DroMel", "OutOfAfrica_2L06", 400),
    Case("GorGor", "GorillaGhost_5P23", 20),
    Case("HomSap", "OutOfAfricaExtendedNeandertalAdmixturePulse_3I21", 5),
    Case("HomSap", "OutOfAfrica_3G09", 20),
    Case("HomSap", "OutOfAfrica_2T12", 20),
    Case("HomSap", "Africa_1T12", 50),
    Case("HomSap", "AmericanAdmixture_4B18", 10),
    Case("HomSap", "OutOfAfricaArchaicAdmixture_5R19", 20),
    Case("HomSap", "Zigzag_1S14", 50),
    Case("HomSap", "AncientEurasia_9K19", 10),
    Case("HomSap", "PapuansOutOfAfrica_10J19", 10),
    Case("HomSap", "AshkSub_7G19", 10),
    Case("HomSap", "OutOfAfrica_4J17", 20),
    Case("HomSap", "Africa_1B08", 40),
    Case("HomSap", "AncientEurope_4A21", 100),
    Case("MusMus", "DomesticusEurope_1F22", 400),
    Case("MusMus", "MusculusKorea_1F22", 400),
    Case("MusMus", "CastaneusIndia_1F22", 2000),
    Case("OrySat", "BottleneckMigration_3C07", 100),
    Case("PanTro", "BonoboGhost_4K19", 50),
    Case("PapAnu", "SinglePopSMCpp_1W22", 200),
    Case("PhoSin", "Vaquita2Epoch_1R22", 1),
    Case("PonAbe", "TwoSpecies_2L11", 20),
)

# One selected comparison per catalog DFE. Reuse the same demographic
# history within species to vary selection while keeping demography fixed.
SELECTION = (
    Case("AraTha", "African3Epoch_1H18", 100, "GammaAdditive_H18"),
    *(Case("DroMel", "African3Epoch_1S16", 1000, dfe)
      for dfe in ("Gamma_H17", "GammaPos_H17", "LognormalPlusPositive_R16")),
    *(Case("HomSap", "Africa_1B08", 40, dfe)
      for dfe in ("Gamma_K17", "Gamma_H17", "LogNormal_H17", "Mixed_K23", "PosNeg_R24", "GammaPos_Z21")),
    Case("MusMus", "MusculusKorea_1F22", 400, "Gamma_B21"),
    Case("PhoSin", "Vaquita2Epoch_1R22", 1, "Gamma_R22"),
)

FAST = (
    "AnaPla.MallardBlackDuck_2L19",
    "AraTha.African3Epoch_1H18.GammaAdditive_H18",
    "HomSap.OutOfAfrica_3G09",
    "HomSap.Africa_1B08.Gamma_K17",
    "OrySat.BottleneckMigration_3C07",
    "PonAbe.TwoSpecies_2L11",
)


def verify_catalog(species):
    """Catch drift between the explicit plans and the installed catalog."""
    species = list(species)
    for field, plan, key in (("demographic_models", DEMOGRAPHIES, "model"),
                             ("dfes", SELECTION, "dfe")):
        actual = {(sp.id, entry.id) for sp in species for entry in getattr(sp, field)}
        expected = {(case.species, getattr(case, key)) for case in plan}
        if actual != expected:
            raise ValueError(f"Unexpected stdpopsim {field} inventory. Differences: {sorted(actual ^ expected)}")


def select(only=None, fast=False, standard=False):
    plan = [c for c in DEMOGRAPHIES + SELECTION if not fast or c.name in FAST]
    if standard:
        # The 0.99 migration fraction makes Q > 1 invalid for this long model.
        plan = [c for c in plan if c.species != "CanFam"]
    if only is not None:
        names = set(only.split(","))
        missing = names.difference(c.name for c in plan)
        if missing:
            raise ValueError(f"Unknown stdpopsim case(s): {sorted(missing)}")
        plan = [c for c in plan if c.name in names]
    return plan
