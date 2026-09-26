



from typing import Any, Dict, List, Optional
import re

def extract_first_number(s: str):
    match = re.search(r'\d+', s)
    return int(match.group()) if match else None


def safe_numeric_average(metrics: Dict[str, Any]) -> float:










    if not metrics:
        return 0.0

    numeric_values = []
    for value in metrics.values():
        if isinstance(value, (int, float)):
            try:

                float_val = float(value)
                if not (float_val != float_val):
                    numeric_values.append(float_val)
            except (ValueError, TypeError, OverflowError):

                continue

    if not numeric_values:
        return 0.0

    return sum(numeric_values) / len(numeric_values)


def safe_numeric_sum(metrics: Dict[str, Any]) -> float:










    if not metrics:
        return 0.0

    numeric_sum = 0.0
    for value in metrics.values():
        if isinstance(value, (int, float)):
            try:

                float_val = float(value)
                if not (float_val != float_val):
                    numeric_sum += float_val
            except (ValueError, TypeError, OverflowError):

                continue

    return numeric_sum


def get_fitness_score(
    metrics: Dict[str, Any], feature_dimensions: Optional[List[str]] = None
) -> float:













    if not metrics:
        return 0.0


    if "combined_score" in metrics:
        try:
            return float(metrics["combined_score"])
        except (ValueError, TypeError):
            pass


    feature_dimensions = feature_dimensions or []
    fitness_metrics = {}

    for key, value in metrics.items():

        if key not in feature_dimensions:
            if isinstance(value, (int, float)):
                try:
                    float_val = float(value)
                    if not (float_val != float_val):
                        fitness_metrics[key] = float_val
                except (ValueError, TypeError, OverflowError):
                    continue


    if not fitness_metrics:
        return safe_numeric_average(metrics)

    return safe_numeric_average(fitness_metrics)


def format_feature_coordinates(metrics: Dict[str, Any], feature_dimensions: List[str]) -> str:










    feature_values = []
    for dim in feature_dimensions:
        if dim in metrics:
            value = metrics[dim]
            if isinstance(value, (int, float)):
                try:
                    float_val = float(value)
                    if not (float_val != float_val):
                        feature_values.append(f"{dim}={float_val:.5g}")
                except (ValueError, TypeError, OverflowError):
                    feature_values.append(f"{dim}={value}")
            else:
                feature_values.append(f"{dim}={value}")

    if not feature_values:
        return "No feature coordinates"

    return ", ".join(feature_values)
