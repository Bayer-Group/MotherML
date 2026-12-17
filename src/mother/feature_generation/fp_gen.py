"""Factory for RDKit fingerprint generators.

:class:`FingerprintFactory` turns a fingerprint type name (``"MorganFP"``, ``"AtomPairFP"``,
``"RDKitFP"`` or ``"TopologicalTorsionFP"``) and a dictionary of options into an RDKit
fingerprint generator from ``rdkit.Chem.rdFingerprintGenerator``. It normalizes a few option
names and fills in defaults first. :class:`~mother.feature_generation.core.FingerprintsGeneric`
and the transformers built on it use the factory.

The module also provides :func:`normalize_chirality_alias`, which renames the snake_case option
``include_chirality`` to RDKit's ``includeChirality``.

Example:
    >>> from rdkit import Chem
    >>> from mother.feature_generation.fp_gen import FingerprintFactory
    >>> factory = FingerprintFactory("MorganFP", {"radius": 2, "fpSize": 64})
    >>> generator = factory.get_fingerprint_generator()
    >>> generator.GetCountFingerprintAsNumPy(Chem.MolFromSmiles("CCO")).shape
    (64,)
"""

import logging
import typing

from rdkit.Chem import rdFingerprintGenerator as rdFG

module_logger: logging.Logger = logging.getLogger(__name__)


def normalize_chirality_alias(parameters: typing.Dict[str, typing.Any]) -> typing.Dict[str, typing.Any]:
    """Rename ``include_chirality`` to RDKit's ``includeChirality`` in place and return the dict.

    RDKit generators reject the snake_case name. If both names are given with different values, the
    snake_case name wins only when it is ``False`` (``includeChirality`` is then the explicit one);
    a ``True`` ``include_chirality`` that disagrees with ``includeChirality`` raises ``ValueError``,
    as it does for the ``*Fingerprints`` transformers.

    Args:
        parameters: Generator options. The dictionary is modified: the key ``include_chirality``
            is removed.

    Returns:
        The same dictionary object. If it had no ``include_chirality`` key, it is unchanged.

    Raises:
        ValueError: If ``include_chirality`` is ``True`` and ``includeChirality`` is given with a
            different value.

    Example:
        >>> from mother.feature_generation.fp_gen import normalize_chirality_alias
        >>> normalize_chirality_alias({"radius": 2, "include_chirality": True})
        {'radius': 2, 'includeChirality': True}
    """
    if "include_chirality" not in parameters:
        return parameters
    snake = parameters.pop("include_chirality")
    camel = parameters.get("includeChirality")
    if camel is None or camel == snake:
        parameters["includeChirality"] = snake
    elif snake:
        raise ValueError(f"include_chirality and includeChirality disagree ({snake} vs {camel}). Pass only one.")
    return parameters


class FingerprintFactory:
    """Create RDKit fingerprint generators from a type name and a dictionary of options.

    The options are the keyword arguments of the RDKit generator function of the type
    (``GetMorganGenerator``, ``GetAtomPairGenerator``, ``GetRDKitFPGenerator`` or
    ``GetTopologicalTorsionGenerator``). The constructor normalizes them, see Args. The factory
    keeps a reference to the dictionary it receives and updates it in place, it does not copy it.

    Args:
        fp_type: The fingerprint type, one of ``supported_types``.
        parameters: Generator options, keyed by RDKit's option names. ``n_bits`` is renamed to
            ``fpSize``. ``include_chirality`` is renamed to ``includeChirality`` for every type
            except ``"RDKitFP"``, which has no chirality option and keeps the key unchanged.
            ``countSimulation`` defaults to ``False`` and ``fpSize`` to 2048 if missing. All other
            keys are passed on to RDKit as they are.

    Attributes:
        supported_types (List[str]): Class attribute with the supported fingerprint types, taken
            from ``rdFingerprintGenerator.FPType``.
        fp_type (str): The fingerprint type.
        parameters (Dict[str, Any]): The normalized generator options.

    Raises:
        ValueError: In the constructor, if ``fp_type`` is not supported, or if ``include_chirality``
            is ``True`` and conflicts with ``includeChirality``.

    Example:
        >>> from mother.feature_generation.fp_gen import FingerprintFactory
        >>> factory = FingerprintFactory("MorganFP", {"radius": 3, "n_bits": 512, "include_chirality": True})
        >>> factory.parameters
        {'radius': 3, 'fpSize': 512, 'includeChirality': True, 'countSimulation': False}
        >>> FingerprintFactory.is_supported("MorganFP")
        True
    """

    supported_types: typing.List[str] = list(rdFG.FPType.names.keys())

    def __init__(self, fp_type: str, parameters: typing.Dict[str, typing.Any]) -> None:
        """Store the type and normalize the options, filling in defaults.

        Args:
            fp_type: The type of fingerprint, one of ``supported_types``.
            parameters: The options for the fingerprint generator. Updated in place, see the
                class docstring.

        Raises:
            ValueError: If ``fp_type`` is not supported, or if ``include_chirality`` is ``True``
                and conflicts with ``includeChirality``.
        """
        if fp_type not in rdFG.FPType.names:
            raise ValueError(f"Unknown fingerprint type: {fp_type}. Allowed types are: {rdFG.FPType.names.keys()}")
        self.fp_type: str = fp_type
        self.parameters: typing.Dict[str, typing.Any] = parameters
        if "n_bits" in self.parameters:
            module_logger.debug("Renaming n_bits to fpSize")
            self.parameters["fpSize"] = self.parameters.pop("n_bits")

        if fp_type != "RDKitFP":  # the RDKit path generator has no chirality option
            normalize_chirality_alias(self.parameters)

        if "countSimulation" not in self.parameters:
            self.parameters["countSimulation"] = False
        if "fpSize" not in self.parameters:
            self.parameters["fpSize"] = 2048
        module_logger.debug("FingerprintFactory initialized with parameters: %s", self.parameters)

    def __str__(self) -> str:
        """Return the class name followed by the instance attributes.

        Returns:
            A string with the instance attributes as ``key=value`` pairs.
        """
        # Collect all instance attributes and their values in a dictionary
        params = vars(self)
        # Format the dictionary into a string of key-value pairs
        params_str = ", ".join(f"{key}={value}" for key, value in params.items())
        return f"{self.__class__.__name__}({params_str})"

    def __repr__(self) -> str:
        """Return the same text as :meth:`__str__`.

        Returns:
            A string with the instance attributes as ``key=value`` pairs.
        """
        return self.__str__()

    def get_fingerprint_generator(self) -> rdFG.FingerprintGenerator64:
        """Create the RDKit fingerprint generator for the stored type and options.

        A new generator is created on every call.

        Returns:
            The RDKit ``FingerprintGenerator64``. Use ``GetFingerprintAsNumPy`` for bits and
            ``GetCountFingerprintAsNumPy`` for counts.

        Raises:
            ValueError: If the fingerprint type is unknown.
            Boost.Python.ArgumentError: If ``parameters`` contains an option that the RDKit
                generator function does not accept. This is RDKit's error type, not a
                ``ValueError``.
        """
        module_logger.info("Creating fingerprint generator '%s'", self.fp_type)
        if self.fp_type == "AtomPairFP":
            return rdFG.GetAtomPairGenerator(**self.parameters)
        elif self.fp_type == "MorganFP":
            return rdFG.GetMorganGenerator(**self.parameters)
        elif self.fp_type == "RDKitFP":
            return rdFG.GetRDKitFPGenerator(**self.parameters)
        elif self.fp_type == "TopologicalTorsionFP":
            return rdFG.GetTopologicalTorsionGenerator(**self.parameters)
        else:
            raise ValueError(f"Unknown fingerprint type: {self.fp_type}")

    @property
    def fpSize(self) -> int:
        """Return the size of the fingerprint.

        Returns:
            The ``fpSize`` option, the number of columns of the fingerprint.
        """
        return self.parameters["fpSize"]

    @property
    def countSimulation(self) -> bool:
        """Return the ``countSimulation`` flag of the fingerprint.

        Returns:
            The ``countSimulation`` option, ``False`` unless it was set.
        """
        return self.parameters["countSimulation"]

    @classmethod
    def is_supported(cls, fp_type: str) -> bool:
        """Check whether a fingerprint type is supported.

        Args:
            fp_type: The fingerprint type name, for example ``"MorganFP"``. The check is
                case-sensitive.

        Returns:
            ``True`` if ``fp_type`` is in ``supported_types``, otherwise ``False``.
        """
        return fp_type in cls.supported_types
