(metadata)=
# Metadata

Metadata lets supported BayBE objects carry descriptive information, such as
descriptions, units and other user-defined context.

It is serialized with the object, so it can be retained when saving and restoring it.
Some components can also use metadata: for example, the
{ref}`LLM recommender <llm_recommender>` includes it in its prompt.

Metadata is descriptive, not a substitute for configuring the optimization problem.
Units do not convert values, and descriptions do not enforce constraints.

## Adding Metadata

Pass a dictionary to the ``metadata`` argument:

```python
from baybe.objectives import SingleTargetObjective
from baybe.parameters import NumericalContinuousParameter
from baybe.targets import NumericalTarget

temperature = NumericalContinuousParameter(
    name="Temperature",
    bounds=(20, 120),
    metadata={
        "description": "Mixture temperature; conversion stalls below 40 °C.",
        "unit": "°C",
        "measured_at": "Reactor outlet",
    },
)

target = NumericalTarget(
    name="Yield",
    metadata={
        "description": "Isolated yield after recrystallization.",
        "unit": "%",
    },
)

objective = SingleTargetObjective(
    target=target,
    metadata={
        "description": (
            "A yield of about 85% is enough for scale-up. Among conditions "
            "reaching it, prefer lower catalyst loading and avoid DMF and NMP, "
            "because catalyst cost and solvent toxicity are not measured as targets."
        )
    },
)
```

For the objects shown above, parameters and targets use
{class}`~baybe.utils.metadata.MeasurableMetadata`, with ``description``, ``unit``
and ``misc`` fields. Objectives use {class}`~baybe.utils.metadata.Metadata`, with
``description`` and ``misc``.

For dictionary inputs, recognized keys populate the corresponding fields; other
user-defined keys are collected in ``misc``:

```python
assert temperature.metadata.unit == "°C"
assert temperature.metadata.misc == {"measured_at": "Reactor outlet"}
```

You can also pass an instance of the appropriate metadata class directly. When using
JSON serialization, choose values that can be serialized to JSON.

## Serialization

Metadata remains available after a serialization roundtrip:

```python
restored = NumericalContinuousParameter.from_json(temperature.to_json())
assert restored.metadata == temperature.metadata
```

See {doc}`serialization` for details on saving and restoring BayBE objects.
