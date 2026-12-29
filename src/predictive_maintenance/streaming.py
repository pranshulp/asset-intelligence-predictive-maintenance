"""Kafka-style LOCAL event simulator (not a real Kafka client).

Implements the concepts a production version would use -- topics,
partitions (keyed by asset), offsets, consumer groups with committed
offsets, at-least-once delivery, retries and a dead-letter topic -- in
memory, so the streaming scoring path can be demoed and tested with zero
infrastructure. To use real Kafka, set KAFKA_BOOTSTRAP_SERVERS /
KAFKA_TOPIC / KAFKA_CONSUMER_GROUP and swap ``InMemoryBroker`` for a client
(e.g. confluent-kafka) behind the same Producer/Consumer interfaces;
see docs/deployment.md. Nothing here connects to a broker.
"""
from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass, field

from .data_quality import check_readings
from .service import assess_readings, readings_from_payload

DEAD_LETTER_SUFFIX = ".DLQ"


@dataclass(frozen=True)
class Record:
    topic: str
    partition: int
    offset: int
    key: str | None
    value: dict


@dataclass(frozen=True)
class RecordMetadata:
    topic: str
    partition: int
    offset: int


class InMemoryBroker:
    """Append-only partitioned log, like a single-node Kafka toy model."""

    def __init__(self, default_partitions: int = 3):
        self.default_partitions = default_partitions
        self._topics: dict[str, list[list[Record]]] = {}
        self._lock = threading.Lock()

    def create_topic(self, topic: str, partitions: int | None = None) -> None:
        with self._lock:
            self._topics.setdefault(topic, [[] for _ in range(partitions or self.default_partitions)])

    def partition_for_key(self, topic: str, key: str | None) -> int:
        partitions = len(self._topics[topic])
        if key is None:
            return 0
        # Stable hash: same asset always lands on the same partition (ordering).
        return int(hashlib.sha256(key.encode()).hexdigest(), 16) % partitions

    def append(self, topic: str, key: str | None, value: dict) -> RecordMetadata:
        self.create_topic(topic)
        with self._lock:
            partition = self.partition_for_key(topic, key)
            log = self._topics[topic][partition]
            record = Record(topic=topic, partition=partition, offset=len(log),
                            key=key, value=value)
            log.append(record)
            return RecordMetadata(topic, partition, record.offset)

    def read(self, topic: str, partition: int, from_offset: int,
             max_records: int = 100) -> list[Record]:
        self.create_topic(topic)
        with self._lock:
            return list(self._topics[topic][partition][from_offset:from_offset + max_records])

    def partition_count(self, topic: str) -> int:
        self.create_topic(topic)
        return len(self._topics[topic])

    def end_offsets(self, topic: str) -> dict[int, int]:
        self.create_topic(topic)
        return {i: len(log) for i, log in enumerate(self._topics[topic])}


class Producer:
    def __init__(self, broker: InMemoryBroker):
        self.broker = broker

    def send(self, topic: str, value: dict, key: str | None = None) -> RecordMetadata:
        # Round-trip through JSON like a real serializer would: catches
        # non-serializable payloads at produce time, not consume time.
        return self.broker.append(topic, key, json.loads(json.dumps(value)))


class Consumer:
    """Consumer-group member with committed offsets (at-least-once)."""

    def __init__(self, broker: InMemoryBroker, topic: str, group_id: str = "scoring"):
        self.broker = broker
        self.topic = topic
        self.group_id = group_id
        self._committed: dict[int, int] = {}
        self._position: dict[int, int] = {}

    def poll(self, max_records: int = 100) -> list[Record]:
        records: list[Record] = []
        for partition in range(self.broker.partition_count(self.topic)):
            start = self._position.get(partition, self._committed.get(partition, 0))
            batch = self.broker.read(self.topic, partition, start, max_records)
            records.extend(batch)
            if batch:
                self._position[partition] = batch[-1].offset + 1
        return records

    def commit(self) -> dict[int, int]:
        self._committed = dict(self._position)
        return dict(self._committed)

    @property
    def committed_offsets(self) -> dict[int, int]:
        return dict(self._committed)

    def lag(self) -> int:
        ends = self.broker.end_offsets(self.topic)
        return sum(end - self._committed.get(partition, 0)
                   for partition, end in ends.items())


@dataclass
class ScoringConsumer:
    """Scores sensor-window events; poison messages go to the DLQ topic."""

    broker: InMemoryBroker
    model: object
    topic: str = "motor-sensor-windows"
    group_id: str = "predictive-maintenance-scoring"
    max_retries: int = 2
    approval_limit_eur: int = 5000
    consumer: Consumer = field(init=False)
    producer: Producer = field(init=False)

    def __post_init__(self):
        self.consumer = Consumer(self.broker, self.topic, self.group_id)
        self.producer = Producer(self.broker)

    @property
    def dead_letter_topic(self) -> str:
        return self.topic + DEAD_LETTER_SUFFIX

    def _score_event(self, event: dict) -> dict:
        readings = readings_from_payload(event["readings"])
        quality = check_readings(readings)
        if quality["status"] == "fail":
            raise ValueError(f"data-quality failure: {quality['issues']}")
        assessment = assess_readings(self.model, readings,
                                     asset_id=str(event.get("asset_id", "asset-unknown")),
                                     approval_limit_eur=self.approval_limit_eur)
        return {"asset_id": assessment.asset_id, "risk_score": assessment.risk_score,
                "probability_failure_within_45_min":
                    assessment.probability_failure_within_45_min,
                "status": assessment.status, "ticket": assessment.ticket,
                "model_type": assessment.model_type,
                "model_version": assessment.model_version}

    def run_once(self, max_records: int = 100) -> dict:
        scored, dead_lettered = [], []
        for record in self.consumer.poll(max_records=max_records):
            last_error: Exception | None = None
            for _attempt in range(self.max_retries + 1):
                try:
                    result = self._score_event(record.value)
                    result.update({"partition": record.partition, "offset": record.offset})
                    scored.append(result)
                    last_error = None
                    break
                except (KeyError, TypeError, ValueError) as exc:
                    last_error = exc
            if last_error is not None:
                # Dead-letter: keep the original payload + error for replay/debug,
                # then commit past it so one poison message cannot stall the group.
                metadata = self.producer.send(self.dead_letter_topic, {
                    "original_topic": record.topic, "partition": record.partition,
                    "offset": record.offset, "key": record.key,
                    "error": str(last_error), "payload": record.value,
                }, key=record.key)
                dead_lettered.append({"partition": record.partition,
                                      "offset": record.offset,
                                      "dlq_offset": metadata.offset,
                                      "error": str(last_error)})
        committed = self.consumer.commit()
        return {"scored": scored, "dead_lettered": dead_lettered,
                "committed_offsets": committed, "lag": self.consumer.lag()}


def simulate_stream(model, events: list[dict], topic: str = "motor-sensor-windows",
                    partitions: int = 3) -> dict:
    """Produce events then consume/score them; returns a JSON-ready summary."""
    broker = InMemoryBroker(default_partitions=partitions)
    broker.create_topic(topic, partitions=partitions)
    producer = Producer(broker)
    produced = [producer.send(topic, event, key=str(event.get("asset_id", "")) or None)
                for event in events]
    result = ScoringConsumer(broker, model, topic=topic).run_once(
        max_records=max(len(events), 1))
    return {"simulator": "local in-memory Kafka-style simulator (not a real broker)",
            "topic": topic, "partitions": partitions,
            "produced": [{"partition": m.partition, "offset": m.offset} for m in produced],
            **result}
