module github.com/skosovsky/ragy/examples/conformance

go 1.27.5

require (
	github.com/openai/openai-go/v3 v3.111.0
	github.com/skosovsky/ragy v0.0.0
	github.com/skosovsky/ragy/adapters/observability/otel v0.0.0
	github.com/skosovsky/ragy/adapters/openai v0.0.0
	go.opentelemetry.io/otel/sdk v1.48.0
	go.opentelemetry.io/otel/trace v1.48.0
)

require (
	github.com/cespare/xxhash/v2 v2.3.0 // indirect
	github.com/coder/websocket v1.8.17 // indirect
	github.com/go-logr/logr v1.4.4 // indirect
	github.com/go-logr/stdr v1.2.2 // indirect
	github.com/google/uuid v1.6.0 // indirect
	github.com/tidwall/gjson v1.22.1 // indirect
	github.com/tidwall/match v1.2.2 // indirect
	github.com/tidwall/pretty v1.4.0 // indirect
	github.com/tidwall/sjson v1.2.12 // indirect
	go.opentelemetry.io/auto/sdk v1.2.2 // indirect
	go.opentelemetry.io/otel v1.48.0 // indirect
	go.opentelemetry.io/otel/log v1.48.0 // indirect
	go.opentelemetry.io/otel/metric v1.48.0 // indirect
	golang.org/x/sys v0.51.0 // indirect
)

replace github.com/skosovsky/ragy => ../..

replace github.com/skosovsky/ragy/adapters/openai => ../../adapters/openai

replace github.com/skosovsky/ragy/adapters/observability/otel => ../../adapters/observability/otel
