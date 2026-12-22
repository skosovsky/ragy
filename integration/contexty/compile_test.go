package ragycontext

import (
	"errors"
	"testing"

	"github.com/skosovsky/contexty"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/retrieval"
)

func TestCompileDelivery(t *testing.T) {
	for _, small := range []bool{false, true} {
		// Arrange.
		a, o := setup(t)
		read := retrieval.UnrestrictedRead()
		p, err := Build(t.Context(), read, a, o)
		if err != nil {
			t.Fatal(err)
		}
		limit := 100
		if small {
			limit = 6
		}
		engine := contexty.NewEngine(
			contexty.WithBudgetPipeline(
				contexty.NewBudgetPipeline(
					contexty.BudgetConfig{Budget: contexty.EffectiveInputBudget(limit)},
					&contexty.FixedEstimator{TokensPerMessage: 5},
				),
			),
		)
		newer := contexty.TextMessage(contexty.RoleUser, "next")
		newer.ID = "next"
		// Act.
		result, err := engine.Compile(
			t.Context(),
			contexty.CompileRequest{History: []contexty.Message{p.Message, newer}},
		)
		if err != nil {
			t.Fatal(err)
		}
		body := serializedMessage(t, result.Payload.History, p.Message.ID)
		got, err := CheckCompiled(t.Context(), read, o.MessageID, p.Public, result.Payload, body)
		// Assert.
		if err != nil {
			t.Fatal(err)
		}
		if small {
			if got != retrieval.DeliveryMissing || body != "" {
				t.Fatal("lost message", got)
			}
		} else if got != retrieval.DeliveryConfirmed || p.Public != body {
			t.Fatal("surviving message", got)
		}
	}
}

func TestCompileRejectsChangedBody(t *testing.T) {
	// Arrange.
	a, o := setup(t)
	read := retrieval.UnrestrictedRead()
	p, err := Build(t.Context(), read, a, o)
	if err != nil {
		t.Fatal(err)
	}
	payload := contexty.AbstractPayload{History: []contexty.Message{p.Message}}
	// Act.
	got, err := CheckCompiled(t.Context(), read, o.MessageID, p.Public, payload, p.Public+" ")
	// Assert.
	if got == retrieval.DeliveryConfirmed || !errors.Is(err, ragy.ErrProtocol) {
		t.Fatal(got, err)
	}
}

func serializedMessage(t *testing.T, history []contexty.Message, id string) string {
	t.Helper()
	var body string
	for _, m := range history {
		if m.ID == id {
			data, e := PublicJSON(m.Role, m.TextContent())
			if e != nil {
				t.Fatal(e)
			}
			body = string(data)
		}
	}
	return body
}

func TestCompiledIdentity(t *testing.T) {
	// Arrange.
	a, o := setup(t)
	read := retrieval.UnrestrictedRead()
	p, err := Build(t.Context(), read, a, o)
	if err != nil {
		t.Fatal(err)
	}
	other := p.Message
	other.Role = contexty.RoleSystem
	for _, payload := range []contexty.AbstractPayload{
		{History: []contexty.Message{p.Message}, Memory: []contexty.Message{p.Message}},
		{History: []contexty.Message{other}},
		{System: []contexty.Message{p.Message}},
	} {
		// Act.
		got, err := CheckCompiled(t.Context(), read, o.MessageID, p.Public, payload, p.Public)
		// Assert.
		if !errors.Is(err, ragy.ErrProtocol) || got == retrieval.DeliveryConfirmed {
			t.Fatal(err, got)
		}
	}
}
