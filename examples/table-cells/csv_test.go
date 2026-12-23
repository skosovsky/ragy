package tablecells

import (
	"errors"
	"os"
	"strings"
	"testing"

	"github.com/skosovsky/ragy/source"
)

func ledgerShape() csvShape {
	return csvShape{
		Comma: ';', Branch: "Филиал", Period: "Период", Article: "Статья", Measure: "Показатель", Amount: "Сумма, коп.",
		BlankMessage: "не заполнено",
	}
}

func ledgerReference() source.Reference {
	return source.Reference{
		Namespace: "finance", Source: "org-a/ledger", Revision: "r3", Transformation: "csv/ledger-v1",
		AccessFingerprint: "org-a", Artifact: "ledger.csv", Representation: "utf8-csv",
	}
}

func ledger(t *testing.T) string {
	t.Helper()
	data, err := os.ReadFile("testdata/ledger.csv")
	if err != nil {
		t.Fatal(err)
	}
	return string(data)
}

// Exports use both line ends. The CRLF text is made here, because Git may rewrite
// line ends of a text fixture.
func TestCSVValuesAddressTheOriginalField(t *testing.T) {
	text := ledger(t)
	for name, data := range map[string]string{"LF": text, "CRLF": strings.ReplaceAll(text, "\n", "\r\n")} {
		t.Run(name, func(t *testing.T) {
			checkLedger(t, data)
		})
	}
}

func checkLedger(t *testing.T, data string) {
	t.Helper()
	// Arrange. A record is written as in the file, up to the amount or to its end.
	want := []struct {
		article, period, measure string
		state                    cellState
		text, record             string
		exact                    bool
	}{
		{"ФОТ", "сентябрь", "факт", filled, "20000", `B;сентябрь;ФОТ;факт;20000`, true},
		{"ФОТ", "октябрь", "план", filled, "20000", `B;октябрь;ФОТ;план;20000`, true},
		{"ФОТ", "октябрь", "факт", filled, "22000", `B;октябрь;ФОТ;факт;"22000"`, false},
		{"Аренда", "сентябрь", "факт", blank, "", "B;сентябрь;Аренда;факт;;Счёт не пришёл", false},
		{"Аренда", "октябрь", "факт", filled, "0", `B;октябрь;Аренда;факт;0`, true},
		{"Возвраты", "октябрь", "факт", filled, "-450", `B;октябрь;Возвраты;факт;-450`, true},
		{"Штрафы", "октябрь", "факт", blank, "", `B;октябрь;Штрафы;факт;"";Нет данных`, false},
	}
	// Act.
	got, err := csvValues(ledgerReference(), data, ledgerShape())
	// Assert.
	if err != nil || len(got) != len(want) {
		t.Fatalf("%d values of %d: %v", len(got), len(want), err)
	}
	var fields accuracy
	for i, w := range want {
		v := got[i]
		start := strings.Index(data, w.record)
		span := source.ByteSpan{Start: start, End: start + len(w.record)}
		if w.state == filled {
			span.Start = start + strings.LastIndex(w.record, ";") + 1
		}
		fields.check(v.Branch == "B")
		fields.check(v.Article == w.article)
		fields.check(v.Period == w.period)
		fields.check(v.Measure == w.measure)
		fields.check(v.State == w.state)
		fields.check(v.Text == w.text)
		fields.check(v.Location.Span == span)
		fields.check(v.Location.Reference == ledgerReference())
		amount := v.Evidence.Fragments()[len(v.Evidence.Fragments())-1]
		if (amount.Precision == source.ExactPrecision) != w.exact {
			t.Fatalf("%s: precision %s for %q", w.article, amount.Precision, data[span.Start:span.End])
		}
		if !strings.HasPrefix(v.Evidence.Text(), "Сумма, коп. | B | "+w.period+" | "+w.measure+" | "+w.article+" | ") {
			t.Fatalf("labels: %q", v.Evidence.Text())
		}
	}
	t.Logf("field accuracy csv: %d of %d", fields.matched, fields.total)
	if fields.matched != fields.total {
		t.Fatal("a field differs from the file")
	}
}

// One export may hold several branches with equal labels and equal amounts.
func TestCSVValuesKeepBranchesApart(t *testing.T) {
	// Arrange.
	data := "Филиал;Период;Статья;Показатель;Сумма, коп.\nA;октябрь;ФОТ;факт;22000\nB;октябрь;ФОТ;факт;22000\n"
	// Act.
	got, err := csvValues(ledgerReference(), data, ledgerShape())
	// Assert.
	if err != nil || len(got) != 2 {
		t.Fatal(got, err)
	}
	for i, branch := range []string{"A", "B"} {
		want := "Сумма, коп. | " + branch + " | октябрь | факт | ФОТ | 22000"
		supports := got[i].Evidence.Supports()
		span := supports[1].Span
		if got[i].Branch != branch || got[i].Evidence.Text() != want ||
			data[span.Start:span.End] != branch ||
			span.Start != strings.Index(data, "\n"+branch+";")+1 {
			t.Fatalf("branch %s: %q", branch, got[i].Evidence.Text())
		}
	}
	if got[0].Location == got[1].Location {
		t.Fatal("two branches share one address")
	}
}

func TestCSVValuesRejectUnaddressableInput(t *testing.T) {
	header := "Филиал;Период;Статья;Показатель;Сумма, коп.;Комментарий\n"
	for name, data := range map[string]string{
		"empty":        "",
		"no amounts":   "Филиал;Период;Статья;Показатель;Итого;Комментарий\nB;октябрь;ФОТ;факт;1;\n",
		"two amounts":  "Филиал;Период;Статья;Показатель;Сумма, коп.;Сумма, коп.\nB;октябрь;ФОТ;факт;1;2\n",
		"short record": header + "B;октябрь;ФОТ;факт;1\n",
		"open quote":   header + "B;октябрь;ФОТ;факт;\"1;\n",
		"no branches":  "Период;Статья;Показатель;Сумма, коп.\nоктябрь;ФОТ;факт;1\n",
		"blank branch": header + ";октябрь;ФОТ;факт;1;\n",
		"blank label":  header + "B;октябрь;;факт;1;\n",
		// The first column is not read, so only the mark itself is wrong.
		"order mark":     "\ufeffКод;" + header + "7;B;октябрь;ФОТ;факт;1;\n",
		"invalid UTF-8":  header + "B;октябрь;ФОТ;факт;1;\xff\n",
		"blank reported": header + ";;;;;\n",
	} {
		t.Run(name, func(t *testing.T) {
			// Act.
			got, err := csvValues(ledgerReference(), data, ledgerShape())
			// Assert.
			if !errors.Is(err, errTable) || got != nil {
				t.Fatalf("%d values: %v", len(got), err)
			}
		})
	}
}
