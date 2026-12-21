module github.com/skosovsky/ragy/adapters/openai

go 1.27.5

require (
	github.com/openai/openai-go/v3 v3.111.0
	github.com/skosovsky/ragy v0.0.0
	golang.org/x/net v0.65.0
)

require (
	github.com/coder/websocket v1.8.17 // indirect
	github.com/tidwall/gjson v1.21.3 // indirect
	github.com/tidwall/match v1.2.0 // indirect
	github.com/tidwall/pretty v1.3.1 // indirect
	github.com/tidwall/sjson v1.2.12 // indirect
	golang.org/x/text v0.45.0 // indirect
)

replace github.com/skosovsky/ragy => ../..
