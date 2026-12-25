"""Adapt v3 native prompt/bundle inference to the original job/row wire contract."""

import time

from .demo_service import METHODS


class Engine:
    def __init__(self, zero_service, few_service=None, *, services=None):
        if zero_service.mode != "live_inference" or not zero_service.zero:
            raise ValueError("A live native zero-shot service is required")
        self.zero_service, self.few_service = zero_service, few_service
        self.services = services or {}

    def run(self, payload, emit):
        start = time.monotonic()
        rows = []
        for method in payload["methods"]:
            began = time.monotonic()
            name, modality, pipeline = METHODS[method]
            row = dict(method=method, name=name, modality=modality, pipeline=pipeline, backbone="metaclip2")
            service = self.services.get(method)
            if service is None:
                service = (
                    self.few_service
                    if method == "fewshot_flat"
                    else self.zero_service
                    if method != "contextual_zero"
                    else None
                )
            if service is None or payload["task"] not in service.metadata.get(
                "tasks", ["6way"] if method == "fewshot_flat" else ["2way", "6way"]
            ):
                row.update(status="unavailable", message="Chưa nạp bundle few-shot phù hợp cho task này")
            else:
                # A worker processes one job at a time; branch choice is not learned.
                original = getattr(service.head, "demo_modality", "image_title")
                try:
                    requested = payload.get("explain", False)
                    emit(
                        dict(
                            status="running",
                            rows=rows,
                            message=(
                                f"{name}: đang đo ảnh hưởng vùng ảnh và cụm chữ"
                                if requested
                                else f"{name}: đang dự đoán"
                            ),
                        )
                    )
                    if method != "fewshot_flat":
                        service.head.demo_modality = modality
                    record = service.infer(
                        dict(
                            image=payload["image"],
                            title=payload["title"],
                            task=payload["task"],
                            language=payload.get("language", "und"),
                            explain=requested,
                            spans=payload.get("spans", []),
                            protected_spans=payload.get("protected_spans", []),
                            display_max_side=1024,
                            occlusion_grid=payload.get("occlusion_grid", 6),
                            text_group_size=payload.get("text_group_size", 1),
                            explanation_seconds=120.0,
                        )
                    )
                    if record["execution_mode"] != "live_inference":
                        raise ValueError("Worker must return fresh live inference")
                    if not requested:
                        record["metadata"].pop("display_image", None)
                    row.update(
                        status="complete" if record["predicted_name"] else "failed",
                        predicted=record["predicted_name"],
                        score=max(record["raw_scores"]) if record["raw_scores"] else None,
                        scores=dict(zip(record["labels"], record["raw_scores"] or [], strict=False)),
                        note="Điểm thô và trạng thái bằng chứng được báo riêng; thời gian gồm phần phân tích nếu bật.",
                        record=record,
                    )
                finally:
                    if method != "fewshot_flat":
                        service.head.demo_modality = original
            row["seconds"] = time.monotonic() - began
            rows.append(row)
            emit(
                dict(
                    status="running", rows=rows, message=f"{len(rows)}/{len(payload['methods'])} phương pháp"
                )
            )
        return dict(
            status="complete",
            rows=rows,
            message="Hoàn tất suy luận trên worker Kaggle",
            elapsed_seconds=time.monotonic() - start,
        )
