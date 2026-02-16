;;; symbol-tokenizer.lisp — Symbol-level vocabulary for consgpt.lisp
;;;
;;; Assigns integer IDs to known CL symbols, syntax tokens, and keywords.
;;; Load this file to populate *vocab* and *next-id*.

(defvar *vocab* (make-hash-table :test #'equal))
(defvar *next-id* 0)

(defun reg (name)
  (unless (gethash name *vocab*)
    (setf (gethash name *vocab*) *next-id*)
    (incf *next-id*)))

(defun reg-all (names)
  (dolist (n names) (reg n)))

;; --- Syntax tokens ---
(reg-all '("(" ")" "'" "`" "," ",@" "." "#'" "#\\" "#("))

;; --- CL standard symbols (from microgpt.lisp) ---
(reg-all '(
  ;; Defining forms
  "DEFVAR" "DEFUN" "DEFSTRUCT"
  ;; Binding forms
  "LET" "LET*" "LABELS" "FLET" "LAMBDA"
  ;; Control flow
  "IF" "WHEN" "UNLESS" "PROGN" "COND"
  ;; Iteration
  "DOTIMES" "DOLIST" "LOOP"
  ;; Assignment
  "SETF" "INCF" "PUSH"
  ;; Declarations
  "DECLARE" "IGNORE"
  ;; Other macros
  "DESTRUCTURING-BIND" "WITH-OPEN-FILE" "AND" "OR" "NOT"
  ;; Sequence functions
  "REDUCE" "MAPCAR" "REMOVE-DUPLICATES" "SORT" "COERCE"
  "LENGTH" "NTH" "SUBSEQ" "APPEND" "LIST" "CONS"
  "NCONC" "NREVERSE"
  ;; Array functions
  "MAKE-ARRAY" "SVREF" "AREF"
  ;; Hash table functions
  "MAKE-HASH-TABLE" "GETHASH" "MAPHASH"
  ;; String / char / IO
  "CONCATENATE" "FORMAT" "STRING-TRIM" "READ-LINE" "CHAR<"
  ;; Type coercion
  "FLOAT" "DOUBLE-FLOAT" "SIMPLE-VECTOR" "STRING"
  ;; Arithmetic
  "+" "-" "*" "/" "=" ">=" ">" "<" "/=" "1+" "1-"
  "MIN" "MAX" "MOD" "EXPT" "SQRT" "LOG" "EXP" "COS"
  ;; Predicates
  "ZEROP" "PLUSP" "NULL" "EQ" "EQUAL"
  ;; Misc
  "ROTATEF" "LOGAND" "RETURN"
  ;; Constants
  "T" "NIL" "PI"))

;; --- LOOP keywords (not CL symbols, but fixed vocabulary in LOOP) ---
(reg-all '(
  "FOR" "FROM" "DOWNTO" "TO" "IN" "ACROSS" "BELOW"
  "REPEAT" "COLLECT" "DO" "FINALLY" "MAXIMIZE"
  "WHILE" "SUMMING" "BY"))

;; --- Common keywords (from microgpt.lisp) ---
(reg-all '(
  ":CONSTRUCTOR" ":DATA" ":GRAD" ":CHILDREN" ":LOCAL-GRADS"
  ":TYPE" ":TEST" ":INITIAL-VALUE" ":INITIAL-ELEMENT"
  ":ELEMENT-TYPE" ":DIRECTION" ":INPUT"))

;; --- Character names (after #\) ---
(reg-all '("SPACE" "TAB" "NEWLINE"))
;; RETURN is already registered as a CL symbol
