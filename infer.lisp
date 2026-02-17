;;; infer.lisp — Generate text from a trained GPT model
;;; Usage: sbcl --script infer.lisp

(load (merge-pathnames "preprocess.lisp" *load-truename*))
(load (merge-pathnames "lexer.lisp" *load-truename*))
(load (merge-pathnames "symbol-tokenizer.lisp" *load-truename*))
(load (merge-pathnames "bpe.lisp" *load-truename*))
(load (merge-pathnames "autograd.lisp" *load-truename*))
(load (merge-pathnames "model.lisp" *load-truename*))
(load (merge-pathnames "checkpoint.lisp" *load-truename*))

;;; ===== Load BPE merges =====

(let ((merges-path (merge-pathnames "bpe-cache.sexp" *load-truename*)))
  (when (probe-file merges-path)
    (build-bpe-vocab (load-merges merges-path))))

;;; ===== BOS token =====

(defvar *bos-id* *next-id*)
(incf *next-id*)

;;; ===== Initialize model and load checkpoint =====

(init-model *next-id*)

(let ((checkpoint-path (merge-pathnames "model-cache.sexp" *load-truename*)))
  (multiple-value-bind (step adam-m adam-v)
      (load-checkpoint checkpoint-path)
    (declare (ignore adam-m adam-v))
    (if step
        (format t "loaded checkpoint: step ~D~%" step)
        (format t "WARNING: no checkpoint found, using random weights~%"))))

;;; ===== Reverse mapping for decoding =====

(defvar *id-to-token* (make-hash-table))

(defun build-reverse-vocab ()
  (clrhash *id-to-token*)
  (maphash (lambda (name id) (setf (gethash id *id-to-token*) name)) *vocab*)
  (when *bpe-vocab*
    (maphash (lambda (name id) (setf (gethash id *id-to-token*) name)) *bpe-vocab*))
  (setf (gethash *bos-id* *id-to-token*) "<BOS>"))

(defun decode-ids (ids)
  "Convert list of token IDs to a string with heuristic spacing."
  (let ((tokens (mapcar (lambda (id) (gethash id *id-to-token* "<?>")) ids))
        (no-space-after '("(" "'" "`" "#'" "#(" "#\\"))
        (no-space-before '(")")))
    (with-output-to-string (out)
      (loop for (tok . rest) on tokens
            do (write-string tok out)
            when (and rest
                      (not (member tok no-space-after :test #'string=))
                      (not (member (car rest) no-space-before :test #'string=)))
            do (write-char #\Space out)))))

(build-reverse-vocab)

;;; ===== Inference =====

(defvar *temperature* 0.8d0)
(defvar *num-samples* 5)

(defun detach-kv-cache (cache-keys cache-vals)
  "Break computation graph references from KV cache entries.
   Preserves val-data (needed for attention) but allows intermediate
   nodes from previous positions to be garbage collected."
  (dotimes (li *n-layer*)
    (dolist (k-vec (svref cache-keys li))
      (dolist (v k-vec)
        (setf (val-children v) nil)
        (setf (val-local-grads v) nil)))
    (dolist (v-vec (svref cache-vals li))
      (dolist (v v-vec)
        (setf (val-children v) nil)
        (setf (val-local-grads v) nil)))))

(format t "~%--- inference (temperature ~,1F) ---~%" *temperature*)

(dotimes (sample-idx *num-samples*)
  (let ((cache-keys (make-array *n-layer* :initial-element nil))
        (cache-vals (make-array *n-layer* :initial-element nil))
        (generated nil)
        (token-id *bos-id*))
    (loop for pos-id below *block-size*
          for logits = (gpt token-id pos-id cache-keys cache-vals)
          for scaled = (mapcar (lambda (v) (vdiv v *temperature*)) logits)
          for probs = (softmax scaled)
          for weights = (mapcar #'val-data probs)
          for next-id = (weighted-choice weights)
          do (detach-kv-cache cache-keys cache-vals)
             (if (= next-id *bos-id*)
                 (return)
                 (progn
                   (push next-id generated)
                   (setf token-id next-id))))
    (format t "sample ~D: ~A~%"
            (1+ sample-idx)
            (decode-ids (nreverse generated)))))
