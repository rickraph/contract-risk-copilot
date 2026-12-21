"""Optional OpenTelemetry tracing to Arize Phoenix.

Set PHOENIX_COLLECTOR_ENDPOINT (e.g. http://127.0.0.1:6006/v1/traces) to turn it on.
Spans use OpenInference attribute names, so Phoenix shows prompts, outputs and latency.
Without the env var (or without the packages) every call here is a no-op."""
import contextlib
import json
import os

_tracer = None


def setup(service_name: str = "contract-risk-copilot"):
    global _tracer
    endpoint = os.environ.get("PHOENIX_COLLECTOR_ENDPOINT")
    if not endpoint:
        return False
    try:
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError:
        print("[tracing] opentelemetry not installed; tracing disabled")
        return False
    provider = TracerProvider(resource=Resource.create({"service.name": service_name,
                                                         "openinference.project.name": service_name}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
    trace.set_tracer_provider(provider)
    _tracer = trace.get_tracer("copilot")
    return True


@contextlib.contextmanager
def span(name: str, kind: str = "CHAIN", **attrs):
    """Usage: with span("extract", kind="CHAIN", doc=name) as s: ...; s.set_attribute(...)"""
    if _tracer is None:
        yield _NoSpan()
        return
    with _tracer.start_as_current_span(name) as s:
        s.set_attribute("openinference.span.kind", kind)
        for k, v in attrs.items():
            s.set_attribute(k, v if isinstance(v, (str, int, float, bool)) else json.dumps(v, default=str))
        yield s


class _NoSpan:
    def set_attribute(self, *a, **k):
        pass
