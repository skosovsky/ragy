# One retrieval message for contexty

Install `github.com/skosovsky/ragy/integration/contexty@v0.12.0` with the
matching ragy root. The package name is `ragycontext`. The module uses
contexty v0.14.2 and requires no memory engine.

Use the same read binding that authorized the artifact. This example assumes
a host tokenizer and a transport that sends one data message unchanged.
The host supplies a unique ID, enforces its request budget and owns history.
Put a message with the tool role in Memory or Tools: contexty v0.14.2 refuses
this plain text message in History and Pending.

```go
p, err := ragycontext.Build(ctx, read, artifact, ragycontext.Options{
    MessageID: id, Role: contexty.RoleUser,
    Prefix: "<data>\n", Suffix: "\n</data>",
    Limits: ragycontext.Limits{
        Bytes: 8192, Runes: 4096, JSONBytes: 16384,
        Tokens: 2048, Tokenizer: tokenizerID, MeasureTokens: countTokens,
    },
})
if err != nil { return err }
result, err := engine.Compile(ctx, contexty.CompileRequest{
    History: []contexty.Message{p.Message},
})
if err != nil { return err }
var wire string
for _, m := range result.Payload.History {
    if m.ID != id { continue }
    body, err := ragycontext.PublicJSON(m.Role, m.TextContent())
    if err != nil { return err }
    wire = string(body)
}
state, err := ragycontext.CheckCompiled(ctx, read, id, p.Public, result.Payload, wire)
if err != nil { return err }
if state != retrieval.DeliveryConfirmed { return errMissingData }
if err := read.Check(ctx); err != nil { return err }
return send(ctx, wire)
```

Treat retrieved text as untrusted input even inside a wrapper. Reject a
move to the system segment, duplicate IDs, changed bytes or extra parts.
The comparison covers one serialized role/text message. If a provider adds
an envelope, check the final representation and budget at that boundary.
A successful comparison proves neither receipt by the server nor coverage
of every source. See [delivery](../../docs/integration.md) and the
[canonical memory example](../../examples/context-bridge).

Run `GOWORK=off go test -race ./...` here for local compilation and budget
tests, including omission during context selection.
