import numpy as np
import pandas as pd
import os
import copy
import hashlib
import json
import logging
import secrets
from typing import Any, Dict, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from qagent.llm.client import OpenAILLM

from qagent.metrics.factor_metrics import (
    align_factor_to_label,
    calc_factor_ic as calc_ic,
    max_centroid_correlation as calc_max_corr_parallel,
)
from qagent.execution.factor_validation import VALIDATOR_VERSION, factor_source_hash

from qagent.llm.review.debugger import Debugger_DF


logger = logging.getLogger(__name__)

_RESTORE_CACHE_VERSION = 1
MARKET_AUXILIARY_COLUMNS = (
    "market_open",
    "market_high",
    "market_low",
    "market_close",
    "market_volume",
)


class FactorsBase:
    def __init__(
        self,
        llm_config: dict = None,
        base_dir: str = None,
        raw_df: pd.DataFrame = None,
        inference_df: pd.DataFrame = None,
        y: pd.Series = None,
        w: pd.Series = None,
        max_clusters: int = 10,
        max_factors_per_cluster: int = 10,
        ic_threshold: float = 0.01,
        corr_threshold: float = 0.7,
        factor_label_lag: int = 1,
        factor_debugger_max_attempts: int = 2,
        factor_debugger_timeout_seconds: float = 300,
        llm: Optional["OpenAILLM"] = None,
    ):
        if not isinstance(factor_label_lag, int) or isinstance(factor_label_lag, bool) or factor_label_lag < 0:
            raise ValueError(
                "factor_label_lag must be a non-negative integer, "
                f"got {factor_label_lag!r}"
            )
        for parameter_name, value in (
            ("max_clusters", max_clusters),
            ("max_factors_per_cluster", max_factors_per_cluster),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{parameter_name} must be a positive integer, got {value!r}")
        self.max_clusters = max_clusters
        self.max_factors_per_cluster = max_factors_per_cluster
        self.factor_base = {}
        self.ic_threshold = ic_threshold
        self.corr_threshold = corr_threshold
        self.base_dir = base_dir
        self.factor_dir = os.path.join(base_dir, 'factors')
        self.restore_cache_dir = os.path.join(base_dir, "restore_cache")
        self.cluster_centroids = {}
        self.raw_df = raw_df
        self.y = y
        self.inference_df = inference_df
        self.w = w
        self.debugger = Debugger_DF(
            llm_config,
            llm=llm,
            max_attempts=factor_debugger_max_attempts,
            timeout_seconds=factor_debugger_timeout_seconds,
            validation_frames=(raw_df, inference_df),
        )
        self.cluster_count = 0
        self.iteration = 0



        self.factor_label_lag = factor_label_lag
        self.last_restore_cache_hit = False
        self.ood_dir = os.path.join(base_dir, "OOD_factors")
        os.makedirs(self.factor_dir, exist_ok=True)
        if not os.path.exists(self.ood_dir):
            os.makedirs(self.ood_dir)

    def __deepcopy__(self, memo):
        cls = self.__class__
        new_obj = cls.__new__(cls)
        memo[id(self)] = new_obj

        shallow_copy_attrs = {"raw_df", "inference_df", "y", "w", "debugger"}
        for key, value in self.__dict__.items():
            if key in shallow_copy_attrs:
                setattr(new_obj, key, copy.copy(value))
            else:
                setattr(new_obj, key, copy.deepcopy(value, memo))
        return new_obj

    def _restore_cache_descriptor(self, batch_factors: List[Dict]) -> Dict[str, Any]:
        factors = []
        for factor_dict in batch_factors:
            if not isinstance(factor_dict, dict):
                continue
            factor_name = factor_dict.get("name")
            cluster_id = factor_dict.get("cluster_id")
            if factor_name is None or cluster_id is None:
                continue
            factor_path = os.path.join(self.factor_dir, f"{factor_name}.parquet")
            file_signature: Dict[str, Any] = {"exists": os.path.isfile(factor_path)}
            if file_signature["exists"]:
                stat = os.stat(factor_path)
                file_signature.update(
                    {
                        "size": int(stat.st_size),
                        "mtime_ns": int(stat.st_mtime_ns),
                    }
                )
            factors.append(
                {
                    "name": str(factor_name),
                    "cluster_id": cluster_id,
                    "file": file_signature,
                }
            )
        return {
            "cache_version": _RESTORE_CACHE_VERSION,
            "factors": factors,
        }

    def _restore_cache_paths(self, descriptor: Dict[str, Any]) -> tuple[str, str]:
        serialized = json.dumps(
            descriptor,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
        cache_id = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
        return (
            os.path.join(self.restore_cache_dir, f"{cache_id}.parquet"),
            os.path.join(self.restore_cache_dir, f"{cache_id}.json"),
        )

    def _load_restore_cache(self, descriptor: Dict[str, Any]) -> bool:
        if not descriptor["factors"]:
            return False
        data_path, metadata_path = self._restore_cache_paths(descriptor)
        if not os.path.isfile(data_path) or not os.path.isfile(metadata_path):
            return False
        try:
            with open(metadata_path, "r", encoding="utf-8") as handle:
                metadata = json.load(handle)
            if metadata.get("descriptor") != descriptor:
                return False
            cached = pd.read_parquet(data_path)
            centroids = {}
            for item in metadata.get("centroids", []):
                column = item.get("column")
                if column not in cached.columns:
                    return False
                centroids[item.get("cluster_id")] = cached[column].rename(None)
            self.cluster_centroids = centroids
            self.last_restore_cache_hit = True
            logger.info(
                "FactorBase active-factor restore cache hit (%d factors, %d clusters).",
                len(descriptor["factors"]),
                len(centroids),
            )
            return True
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            logger.warning("Unable to load FactorBase restore cache; rebuilding it.", exc_info=True)
            return False

    def _write_restore_cache(
        self,
        batch_factors: List[Dict],
        centroids: Dict[Any, pd.Series],
    ) -> None:
        descriptor = self._restore_cache_descriptor(batch_factors)
        if not descriptor["factors"] or not centroids:
            return
        os.makedirs(self.restore_cache_dir, exist_ok=True)
        data_path, metadata_path = self._restore_cache_paths(descriptor)
        columns = {}
        centroid_metadata = []
        for position, (cluster_id, centroid) in enumerate(centroids.items()):
            column = f"centroid_{position}"
            columns[column] = centroid
            centroid_metadata.append({"column": column, "cluster_id": cluster_id})
        temporary_data_path = f"{data_path}.tmp"
        pd.DataFrame(columns).to_parquet(temporary_data_path)
        os.replace(temporary_data_path, data_path)

        temporary_metadata_path = f"{metadata_path}.tmp"
        with open(temporary_metadata_path, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "descriptor": descriptor,
                    "centroids": centroid_metadata,
                },
                handle,
                ensure_ascii=True,
                indent=2,
                default=str,
            )
        os.replace(temporary_metadata_path, metadata_path)

    def init_from_batch(self, batch_factors: List[Dict]):
        self.iteration = 0
        factor_base = {}
        self.cluster_centroids = {}
        self.last_restore_cache_hit = False
        cluster_to_factors: Dict[int, List[pd.Series]] = {}

        for factor_dict in batch_factors:
            if not isinstance(factor_dict, dict):
                continue
            factor_name = factor_dict.get("name")
            cluster_id = factor_dict.get("cluster_id")
            if factor_name is None or cluster_id is None:
                continue
            if factor_base.get(cluster_id) is None:
                factor_base[cluster_id] = []
            factor_base[cluster_id].append(factor_dict)

        self.factor_base = factor_base
        self.cluster_count = max(self.factor_base.keys()) + 1 if self.factor_base else 0
        descriptor = self._restore_cache_descriptor(batch_factors)
        if self._load_restore_cache(descriptor):
            return

        for factor_dict in batch_factors:
            if not isinstance(factor_dict, dict):
                continue
            factor_name = factor_dict.get("name")
            cluster_id = factor_dict.get("cluster_id")
            if factor_name is None or cluster_id is None:
                continue
            factor_path = os.path.join(self.factor_dir, f"{factor_name}.parquet")
            if not os.path.exists(factor_path):
                continue

            factor_obj = self._as_factor_series(pd.read_parquet(factor_path), factor_name)

            cluster_to_factors.setdefault(cluster_id, []).append(factor_obj)
        for cluster_id, factors in cluster_to_factors.items():
            stacked = pd.concat(factors, axis=1)
            self.cluster_centroids[cluster_id] = stacked.mean(axis=1)
        self._write_restore_cache(batch_factors, self.cluster_centroids)

    def get_available_columns(self):
        factor_names = self._get_factor_name()
        factor_names = [self.y.name] + [self.w.name] + factor_names + list(self.raw_df.columns)

    def _get_factor_name(self):
        factor_name = []
        for factor_list in self.factor_base.values():
            for factor_dict in factor_list:
                factor_name.append(factor_dict['name'])
        return factor_name

    def _factor_name_exists(self, name: str) -> bool:
        if name in self._get_factor_name():
            return True
        factor_path = os.path.join(self.factor_dir, f"{name}.parquet")
        return os.path.exists(factor_path)

    def _reserved_input_columns(self) -> set[str]:
        reserved = {"date", "stock_code", "y", "w", "yhat"}
        for df in (self.raw_df, self.inference_df):
            if isinstance(df, pd.DataFrame):
                reserved.update(str(col) for col in df.columns)
        for series in (self.y, self.w):
            if isinstance(series, pd.Series) and series.name is not None:
                reserved.add(str(series.name))
        return reserved

    def _factor_name_conflicts(self, name: str) -> bool:
        return name in self._reserved_input_columns()

    @staticmethod
    def _as_factor_series(factor_obj: Any, factor_name: str) -> pd.Series:
        if isinstance(factor_obj, pd.Series):
            series = factor_obj
        elif isinstance(factor_obj, pd.DataFrame):
            if factor_obj.shape[1] == 0:
                raise ValueError(f"Empty DataFrame loaded for factor {factor_name}")
            series = factor_obj[factor_name] if factor_name in factor_obj.columns else factor_obj.iloc[:, 0]
        else:
            raise TypeError(f"factor must be Series or DataFrame, got {type(factor_obj)}")


        series.name = factor_name
        if isinstance(series.index, pd.MultiIndex) and series.index.nlevels >= 2:
            date_idx = series.index.get_level_values(0)
            stock_idx = series.index.get_level_values(1)


            if pd.api.types.is_datetime64_any_dtype(date_idx):
                date_int = pd.to_datetime(date_idx).strftime('%Y%m%d').astype(int)
                series.index = pd.MultiIndex.from_arrays([date_int, stock_idx], names=['date', 'stock_code'])
            elif not pd.api.types.is_integer_dtype(date_idx):

                date_int = pd.to_numeric(date_idx, errors='coerce').astype(int)
                series.index = pd.MultiIndex.from_arrays([date_int, stock_idx], names=['date', 'stock_code'])

        return series

    def _write_factor_data(self,factor: pd.Series, factor_dict: dict):
        os.makedirs(self.factor_dir, exist_ok=True)
        factor_path = os.path.join(self.factor_dir, f"{factor_dict['name']}.parquet")
        if isinstance(factor, pd.Series):
            factor.to_frame(name=factor_dict["name"]).to_parquet(factor_path)
        elif isinstance(factor, pd.DataFrame):
            factor.to_parquet(factor_path)
        else:
            raise TypeError(f"factor must be Series or DataFrame, got {type(factor)}")

    def _ood_cache_metadata_path(self, factor_name: str) -> str:
        return os.path.join(self.ood_dir, f"{factor_name}.validation.json")

    def _input_signature(self) -> Dict[str, Any]:
        signature: Dict[str, Any] = {}
        for label, frame in (("search", self.raw_df), ("inference", self.inference_df)):
            if not isinstance(frame, pd.DataFrame) or frame.empty:
                signature[label] = {"rows": 0, "dates": []}
                continue
            dates = frame.index.get_level_values(0)
            signature[label] = {
                "rows": int(len(frame)),
                "dates": [str(dates.min()), str(dates.max())],
                "columns": [str(column) for column in frame.columns],
            }
        return signature

    def _ood_cache_is_valid(self, factor_name: str, source: str, factor_sign: int) -> bool:
        metadata_path = self._ood_cache_metadata_path(factor_name)
        if not os.path.exists(metadata_path):
            return False
        try:
            with open(metadata_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)
        except (OSError, json.JSONDecodeError):
            return False
        return (
            metadata.get("validator_version") == VALIDATOR_VERSION
            and metadata.get("source_hash") == factor_source_hash(source)
            and metadata.get("status") == "passed"
            and metadata.get("factor_sign") == factor_sign
            and metadata.get("input_signature") == self._input_signature()
        )

    def _write_ood_cache_metadata(
        self,
        factor_name: str,
        validation: Dict[str, Any],
        factor_sign: int,
    ) -> None:
        metadata_path = self._ood_cache_metadata_path(factor_name)
        payload = dict(validation)
        payload["factor_sign"] = factor_sign
        payload["input_signature"] = self._input_signature()
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2, default=str)

    @staticmethod
    def _factor_sign(factor_dict: Dict[str, Any]) -> int:
        factor_sign = factor_dict.get("factor_sign", 1)
        if factor_sign not in {-1, 1}:
            raise ValueError(f"factor_sign must be -1 or 1, got {factor_sign!r}")
        return int(factor_sign)

    def _cluster_has_capacity(self, cluster_id: int) -> bool:
        return len(self.factor_base.get(cluster_id, [])) < self.max_factors_per_cluster

    def _can_create_cluster(self) -> bool:
        return len(self.factor_base) < self.max_clusters

    def _recalculate_cluster_centroid(self,cluster_id: int,factor: pd.Series):
        ori_centroid = self.cluster_centroids[cluster_id]
        ori_len = len(self.factor_base[cluster_id])
        new_centroid = (ori_centroid * ori_len + factor) / (ori_len + 1)
        self.cluster_centroids[cluster_id] = new_centroid

    def add_factor(self, factor: pd.Series, factor_dict: Dict):

        cluster_id = factor_dict['cluster_id']
        if not self._cluster_has_capacity(cluster_id):
            raise ValueError(f"Cluster {cluster_id} reached max_factors_per_cluster")
        self._recalculate_cluster_centroid(factor_dict['cluster_id'],factor)
        self.factor_base[factor_dict['cluster_id']].append(factor_dict)
        self._write_factor_data(factor, factor_dict)

    def add_cluster(self, factor: pd.Series, factor_dict: dict):

        if not self._can_create_cluster():
            raise ValueError("FactorBase reached max_clusters")
        self.factor_base[self.cluster_count] = [factor_dict]
        self.cluster_centroids[self.cluster_count] = factor
        self._write_factor_data( factor, factor_dict)
        self.cluster_count += 1

    def _apply_factor(self, info_dict:Dict[str, str]):
        func = str(info_dict.get("func") or "")
        name = info_dict.get("name")
        factor_sign = self._factor_sign(info_dict)
        factor_path = os.path.join(self.ood_dir, f"{name}.parquet")
        if os.path.exists(factor_path) and self._ood_cache_is_valid(name, func, factor_sign):
            cached_factor = pd.read_parquet(factor_path)
            return self._as_factor_series(cached_factor, name)
        try:
            factor_func = self.debugger._load_factor_func(func)
            validation = info_dict.get("validation")
            if not isinstance(validation, dict) or (
                validation.get("validator_version") != VALIDATOR_VERSION
                or validation.get("source_hash") != factor_source_hash(func)
            ):
                validation = self.debugger._check_information_leakage(
                    factor_func,
                    frames=(self.raw_df, self.inference_df),
                )
                validation = dict(validation)
                validation["source_hash"] = factor_source_hash(func)
                info_dict["validation"] = validation



            full_input = pd.concat([self.raw_df, self.inference_df], axis=0).sort_index()
            full_input = full_input.loc[~full_input.index.duplicated(keep="last")]
            full_factor = self.debugger._run_factor_func(factor_func, full_input)
            factor = full_factor.reindex(self.inference_df.index)
            factor = self._as_factor_series(factor, name) * factor_sign
            factor.name = name
            if isinstance(factor, pd.Series):
                factor.to_frame(name=name).to_parquet(factor_path)
                self._write_ood_cache_metadata(name, validation, factor_sign)
                return self._as_factor_series(factor, name)
            if isinstance(factor, pd.DataFrame):
                factor.to_parquet(factor_path)
                self._write_ood_cache_metadata(name, validation, factor_sign)
                return self._as_factor_series(factor, name)
            raise TypeError(f"factor must be Series or DataFrame, got {type(factor)}")
        except Exception as e:
            print(f"Error applying factor {name}: {e}")
            return None

    def generate_factors(self, factor_dict: Dict[str, Dict[str, str]]):
        self.iteration += 1
        self.feedback = copy.deepcopy(factor_dict)
        for name, info_dict in factor_dict.items():
            old_name = name
            new_name = name
            while self._factor_name_exists(new_name) or self._factor_name_conflicts(new_name):
                new_name = f"{new_name}_x{secrets.token_hex(4)}"
            if new_name != old_name:
                self.feedback[new_name] = self.feedback.pop(old_name)
            name = new_name
            info_dict['name'] = new_name
            self.feedback[name]['name'] = new_name
            error, factor = self.debugger.debug(info_dict, self.raw_df)


            self.feedback[name].update(copy.deepcopy(info_dict))
            if error is None:
                factor_for_label = align_factor_to_label(factor, self.factor_label_lag)
                ic = calc_ic(factor_for_label, self.y, self.w)
                self.feedback[name]['ic'] = ic
                self.feedback[name]['factor_label_lag'] = self.factor_label_lag
                self.feedback[name]['factor_sign'] = 1
                if np.isnan(ic):
                    self.feedback[name]['feedback'] = 'rejected: error (nan ic)'
                    continue
                info_dict['ic'] = ic
                info_dict['factor_label_lag'] = self.factor_label_lag
                info_dict['factor_sign'] = 1
                if abs(ic) < self.ic_threshold:
                    self.feedback[name]['feedback'] = 'rejected: low_ic'
                    continue
                max_corr, max_cluster_id = calc_max_corr_parallel(factor, self.cluster_centroids,self.w)
                if np.isnan(max_corr):
                    if not self._can_create_cluster():
                        self.feedback[name]['feedback'] = 'rejected: max_clusters'
                        continue
                    created_cluster_id = self.cluster_count
                    info_dict['cluster_id'] = created_cluster_id
                    info_dict['iteration'] = self.iteration
                    self.add_cluster(factor, info_dict)
                    self.feedback[name]['feedback'] = 'accepted'
                    self.feedback[name]['cluster_id'] = created_cluster_id
                    self.feedback[name]['iteration'] = self.iteration
                    continue
                if max_corr<0:
                    max_corr = -max_corr
                    factor = -factor
                    ic = -ic
                    info_dict['ic'] = ic
                    info_dict['factor_sign'] = -1
                    self.feedback[name]['ic'] = ic
                    self.feedback[name]['factor_sign'] = -1
                if max_corr > self.corr_threshold:
                    if not self._cluster_has_capacity(max_cluster_id):
                        self.feedback[name]['feedback'] = 'rejected: cluster_capacity'
                        continue
                    info_dict['cluster_id'] = max_cluster_id
                    info_dict['iteration'] = self.iteration
                    self.add_factor(factor, info_dict)
                    self.feedback[name]['feedback'] = 'accepted'
                    self.feedback[name]['cluster_id'] = max_cluster_id
                    self.feedback[name]['iteration'] = self.iteration
                else:
                    if not self._can_create_cluster():
                        self.feedback[name]['feedback'] = 'rejected: max_clusters'
                        continue
                    created_cluster_id = self.cluster_count
                    info_dict['cluster_id'] = created_cluster_id
                    info_dict['iteration'] = self.iteration
                    self.add_cluster(factor, info_dict)
                    self.feedback[name]['feedback'] = 'accepted'
                    self.feedback[name]['cluster_id'] = created_cluster_id
                    self.feedback[name]['iteration'] = self.iteration
            else:
                self.feedback[name]['feedback'] = 'rejected: error ('+error+')'
        return self.feedback

    def get_factor_base_summary(self):
        factor_base_summary = {}
        for cluster_id, cluster_factors in self.factor_base.items():
            factor_num = len(cluster_factors)

            centroid_ic = np.nan
            centroid_factor = self.cluster_centroids.get(cluster_id)
            if centroid_factor is not None and self.y is not None and self.w is not None:
                try:
                    centroid_for_label = align_factor_to_label(
                        centroid_factor,
                        self.factor_label_lag,
                    )
                    centroid_ic = calc_ic(centroid_for_label, self.y, self.w)
                except Exception:
                    centroid_ic = np.nan

            factor_ics = []
            for factor_info in cluster_factors:
                if isinstance(factor_info, dict):
                    ic_value = factor_info.get("ic", np.nan)
                else:
                    ic_value = np.nan
                if pd.notna(ic_value):
                    factor_ics.append(float(ic_value))

            max_factor_ic = max(factor_ics) if factor_ics else np.nan
            factor_base_summary[f"c_{cluster_id}_num"] = factor_num
            factor_base_summary[f"c_{cluster_id}_cenic"] = centroid_ic
            factor_base_summary[f"c_{cluster_id}_maxic"] = max_factor_ic

        return factor_base_summary


    def get_feedback_summary(self):
        if not hasattr(self, "feedback") or not isinstance(self.feedback, dict) or len(self.feedback) == 0:
            return 0, 0, "No feedback is available to summarize."

        total_factor_num = len(self.feedback)
        accepted_names = set()
        for factor_name, info in self.feedback.items():
            if isinstance(info, dict) and info.get("feedback") == "accepted":
                accepted_names.add(factor_name)
        accepted_factor_num = len(accepted_names)

        cluster_counts = {}
        for cluster_id, factor_list in self.factor_base.items():
            count = 0
            for factor_info in factor_list:
                if not isinstance(factor_info, dict):
                    continue
                factor_name = factor_info.get("name")
                if factor_name in accepted_names:
                    count += 1
            if count > 0:
                cluster_counts[cluster_id] = count

        if not cluster_counts:
            text = (
                f"This iteration produced {total_factor_num} factors, with {accepted_factor_num} accepted;\n"
                "accepted factors have not been assigned to any cluster yet."
            )
            return total_factor_num, accepted_factor_num, text

        cluster_desc = ", ".join(
            [f"cluster_{cluster_id}: {count}" for cluster_id, count in sorted(cluster_counts.items())]
        )
        text = (
            f"This iteration produced {total_factor_num} factors, with {accepted_factor_num} accepted;\n"
            f"accepted factors were assigned as follows: {cluster_desc}."
        )
        return total_factor_num, accepted_factor_num, text

    def get_factor_data(self, factor_list: List[Dict[str, Any]]):
        train_df = {}
        inference_df = {}
        for factor_info in factor_list:
            name = factor_info.get("name")
            if not name:
                continue
            factor_path = os.path.join(self.factor_dir, f"{name}.parquet")
            if not os.path.exists(factor_path):
                continue
            factor_obj = self._as_factor_series(pd.read_parquet(factor_path), name)
            inference_factor = self._apply_factor(factor_info)
            if inference_factor is None:
                continue
            inference_df[name] = inference_factor
            train_df[name] = factor_obj


        if not train_df:
            train_df = pd.DataFrame(index=self.raw_df.index)
            inference_df = pd.DataFrame(index=self.inference_df.index)
        else:
            train_df = pd.DataFrame(train_df)
            inference_df = pd.DataFrame(inference_df)

        return train_df, inference_df

    @staticmethod
    def _model_passthrough_data(frame: pd.DataFrame) -> pd.DataFrame:

        auxiliary_columns = [
            column for column in MARKET_AUXILIARY_COLUMNS if column in frame.columns
        ]
        return frame.drop(columns=auxiliary_columns)

    def get_input_data(self, factor_list: List[Dict[str, Any]]):
        train_df, inference_df = self.get_factor_data(factor_list)
        train_raw = self._model_passthrough_data(self.raw_df)
        inference_raw = self._model_passthrough_data(self.inference_df)
        train_df = pd.concat([train_df, train_raw], axis=1)
        inference_df = pd.concat([inference_df, inference_raw], axis=1)
        return train_df, inference_df
