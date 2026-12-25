module github.com/skosovsky/ragy/examples/local-models

go 1.27.5

replace github.com/skosovsky/ragy => ../..

replace github.com/skosovsky/ragy/adapters/openai => ../../adapters/openai

replace github.com/skosovsky/ragy/adapters/tei => ../../adapters/tei

require (
	github.com/skosovsky/ragy v0.0.0
	github.com/skosovsky/ragy/adapters/openai v0.0.0
	github.com/skosovsky/ragy/adapters/tei v0.0.0
)

require (
	github.com/coder/websocket v1.8.17 // indirect
	github.com/openai/openai-go/v3 v3.111.0 // indirect
	github.com/tidwall/gjson v1.22.1 // indirect
	github.com/tidwall/match v1.2.2 // indirect
	github.com/tidwall/pretty v1.4.0 // indirect
	github.com/tidwall/sjson v1.2.12 // indirect
)
