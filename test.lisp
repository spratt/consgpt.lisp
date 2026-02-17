;;; test.lisp — Minimal test harness and tests for the tokenizer
;;; Usage: sbcl --script test.lisp

(load (merge-pathnames "preprocess.lisp" *load-truename*))
(load (merge-pathnames "lexer.lisp" *load-truename*))
(load (merge-pathnames "symbol-tokenizer.lisp" *load-truename*))

;;; ===== Test harness =====

(defvar *tests-run* 0)
(defvar *tests-passed* 0)
(defvar *tests-failed* 0)

(defun test-equal (name expected actual)
  (incf *tests-run*)
  (if (equal expected actual)
      (incf *tests-passed*)
      (progn
        (incf *tests-failed*)
        (format t "FAIL: ~A~%  expected: ~S~%  actual:   ~S~%" name expected actual))))

(defun test-true (name value)
  (incf *tests-run*)
  (if value
      (incf *tests-passed*)
      (progn
        (incf *tests-failed*)
        (format t "FAIL: ~A~%  expected truthy, got: ~S~%" name value))))

;;; ===== Preprocessor tests =====

(test-equal "strip-comment-lines: removes comment lines"
  (format nil "code~%")
  (strip-comment-lines (format nil "; comment~%code~%")))

(test-equal "strip-comment-lines: preserves indented code"
  (format nil "  (foo)~%")
  (strip-comment-lines (format nil "  (foo)~%")))

(test-equal "strip-comment-lines: removes indented comments"
  ""
  (strip-comment-lines (format nil "  ; indented comment~%")))

(test-equal "strip-comment-lines: empty string"
  ""
  (strip-comment-lines ""))

(test-equal "strip-comment-lines: preserves inline semicolons"
  (format nil "(format t \"a;b\")~%")
  (strip-comment-lines (format nil "(format t \"a;b\")~%")))

;;; ===== Lexer tests =====

;; Basic tokens
(test-equal "tokenize: parens"
  '("(" ")")
  (tokenize "()"))

(test-equal "tokenize: nested parens"
  '("(" "(" ")" ")")
  (tokenize "(())"))

(test-equal "tokenize: symbol upcased"
  '("DEFUN")
  (tokenize "defun"))

(test-equal "tokenize: already uppercase"
  '("DEFUN")
  (tokenize "DEFUN"))

(test-equal "tokenize: mixed case"
  '("DEFUN")
  (tokenize "Defun"))

;; Whitespace handling
(test-equal "tokenize: spaces between tokens"
  '("(" "DEFUN" "FOO" "(" ")" ")")
  (tokenize "(defun foo ())"))

(test-equal "tokenize: tabs and newlines"
  '("A" "B")
  (tokenize (format nil "a~%~Tb")))

(test-equal "tokenize: empty string"
  nil
  (tokenize ""))

;; Quote and backquote
(test-equal "tokenize: quote"
  '("'" "(" "A" "B" ")")
  (tokenize "'(a b)"))

(test-equal "tokenize: backquote"
  '("`" "(" "A" "," "B" ")")
  (tokenize "`(a ,b)"))

(test-equal "tokenize: comma-at"
  '("`" "(" ",@" "X" ")")
  (tokenize "`(,@x)"))

;; String literals
(test-equal "tokenize: simple string"
  '("(" "FORMAT" "T" "\"hello\"" ")")
  (tokenize "(format t \"hello\")"))

(test-equal "tokenize: string with escaped quote"
  '("\"a\\\"b\"")
  (tokenize "\"a\\\"b\""))

(test-equal "tokenize: empty string literal"
  '("\"\"")
  (tokenize "\"\""))

;; Numbers (unknown tokens, passed through)
(test-equal "tokenize: integer"
  '("42")
  (tokenize "42"))

(test-equal "tokenize: float"
  '("0.5D0")
  (tokenize "0.5d0"))

(test-equal "tokenize: negative number"
  '("-1.0D0")
  (tokenize "-1.0d0"))

;; Keywords
(test-equal "tokenize: keyword"
  '(":TEST")
  (tokenize ":test"))

;; Dispatch macros
(test-equal "tokenize: function shorthand"
  '("#'" "FOO")
  (tokenize "#'foo"))

(test-equal "tokenize: character literal"
  '("#\\" "SPACE")
  (tokenize "#\\Space"))

(test-equal "tokenize: vector literal"
  '("#(" "1" "2" "3" ")")
  (tokenize "#(1 2 3)"))

(test-equal "tokenize: hex literal"
  '("#XFF")
  (tokenize "#xff"))

;; Comments
(test-equal "tokenize: inline comment skipped"
  '("A")
  (tokenize (format nil "a ; comment~%")))

(test-equal "tokenize: block comment skipped"
  '("A" "B")
  (tokenize "a #| block comment |# b"))

(test-equal "tokenize: nested block comments"
  '("A" "B")
  (tokenize "a #| outer #| inner |# still outer |# b"))

;; Dot
(test-equal "tokenize: dotted pair"
  '("(" "A" "." "B" ")")
  (tokenize "(a . b)"))

;; Complete s-expression
(test-equal "tokenize: defun form"
  '("(" "DEFUN" "ADD" "(" "A" "B" ")" "(" "+" "A" "B" ")" ")")
  (tokenize "(defun add (a b) (+ a b))"))

;;; ===== Vocabulary tests =====

(test-true "vocab: all 978 CL symbols registered"
  (let ((missing 0))
    (do-external-symbols (s (find-package "COMMON-LISP"))
      (unless (gethash (symbol-name s) *vocab*)
        (incf missing)))
    (zerop missing)))

(test-equal "vocab: total size is 1016"
  1016 *next-id*)

;; Syntax tokens have IDs
(test-true "vocab: ( is registered"
  (gethash "(" *vocab*))

(test-true "vocab: ) is registered"
  (gethash ")" *vocab*))

(test-true "vocab: #' is registered"
  (gethash "#'" *vocab*))

(test-true "vocab: #\\ is registered"
  (gethash "#\\" *vocab*))

;; CL symbols have IDs
(test-true "vocab: DEFUN is registered"
  (gethash "DEFUN" *vocab*))

(test-true "vocab: MAPCAR is registered"
  (gethash "MAPCAR" *vocab*))

(test-true "vocab: + is registered"
  (gethash "+" *vocab*))

;; LOOP keywords have IDs
(test-true "vocab: FOR is registered"
  (gethash "FOR" *vocab*))

(test-true "vocab: COLLECT is registered"
  (gethash "COLLECT" *vocab*))

;; Common keywords have IDs
(test-true "vocab: :TEST is registered"
  (gethash ":TEST" *vocab*))

(test-true "vocab: :TYPE is registered"
  (gethash ":TYPE" *vocab*))

;; User-defined names are NOT in vocab
(test-true "vocab: user name not registered"
  (null (gethash "MY-FUNCTION" *vocab*)))

;; No duplicate IDs
(test-true "vocab: no duplicate IDs"
  (let ((seen (make-hash-table)))
    (maphash (lambda (name id)
               (declare (ignore name))
               (setf (gethash id seen) t))
             *vocab*)
    (= (hash-table-count seen) (hash-table-count *vocab*))))

;;; ===== Integration tests =====

(test-equal "integration: simple form tokenized and looked up"
  '(0 1)  ; "(" = 0, ")" = 1
  (mapcar (lambda (tok) (gethash tok *vocab*))
          (tokenize "()")))

(test-equal "integration: known tokens get IDs, unknown get nil"
  (list (gethash "(" *vocab*)
        (gethash "DEFUN" *vocab*)
        nil  ; user-defined name
        (gethash "(" *vocab*)
        (gethash ")" *vocab*)
        nil  ; number
        (gethash ")" *vocab*))
  (mapcar (lambda (tok) (gethash tok *vocab*))
          (tokenize "(defun foo () 42)")))

(test-equal "integration: preprocess then tokenize"
  '("(" "+" "A" "B" ")")
  (tokenize (strip-comment-lines (format nil "; comment~%(+ a b)~%"))))

;;; ===== Summary =====

(format t "~%~D tests run, ~D passed, ~D failed~%"
        *tests-run* *tests-passed* *tests-failed*)
