;;; test-harness.lisp — Minimal test harness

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

(defun test-summary ()
  (format t "~%~D tests run, ~D passed, ~D failed~%"
          *tests-run* *tests-passed* *tests-failed*))
