//go:build ignore

// Index test declarations from the exact go list build context.
package main

import (
	"encoding/json"
	"go/ast"
	"go/doc"
	"go/parser"
	"go/token"
	"io"
	"log"
	"os"
	"path/filepath"
	"strings"
	"unicode"
	"unicode/utf8"
)

func main() {
	input := json.NewDecoder(os.Stdin)
	output := json.NewEncoder(os.Stdout)
	for {
		var pkg struct {
			Dir, ImportPath           string
			TestGoFiles, XTestGoFiles []string
		}
		if err := input.Decode(&pkg); err == io.EOF {
			return
		} else if err != nil {
			log.Fatal(err)
		}
		for _, name := range append(pkg.TestGoFiles, pkg.XTestGoFiles...) {
			file, err := parser.ParseFile(
				token.NewFileSet(),
				filepath.Join(pkg.Dir, name),
				nil,
				parser.SkipObjectResolution|parser.ParseComments,
			)
			if err != nil {
				log.Fatal(err)
			}
			for _, decl := range file.Decls {
				if fn, ok := decl.(*ast.FuncDecl); ok && fn.Recv == nil && runnable(fn) {
					if err := output.Encode([3]string{pkg.ImportPath, fn.Name.Name, name}); err != nil {
						log.Fatal(err)
					}
				}
			}
			for _, ex := range doc.Examples(file) {
				if ex.Output != "" || ex.EmptyOutput {
					if err := output.Encode([3]string{pkg.ImportPath, "Example" + ex.Name, name}); err != nil {
						log.Fatal(err)
					}
				}
			}
		}
	}
}

// Go validates signatures at build time. TestMain(*testing.T) is an
// ordinary test, while TestMain(*testing.M) controls the whole package.
func runnable(fn *ast.FuncDecl) bool {
	name := fn.Name.Name
	if name == "TestMain" {
		ptr, ok := fn.Type.Params.List[0].Type.(*ast.StarExpr)
		if !ok {
			return false
		}
		switch arg := ptr.X.(type) {
		case *ast.Ident:
			return arg.Name == "T"
		case *ast.SelectorExpr:
			return arg.Sel.Name == "T"
		}
		return false
	}
	for _, prefix := range []string{"Test", "Benchmark", "Fuzz"} {
		if rest, ok := strings.CutPrefix(name, prefix); ok {
			first, _ := utf8.DecodeRuneInString(rest)
			return !unicode.IsLower(first)
		}
	}
	return false
}
