;;; emacs-speech-merge.el --- Trilingual 3-way merge & inline suggestions -*- lexical-binding: t; -*-

;;; Commentary:
;; Leaf module (zero project-internal `require's) implementing:
;; - Leaf dynamic guard `emacs-speech--internal-edit-p'.
;; - Pure trilingual tokenization, canonical left-shift Myers diff,
;;   adjacent gap merging, transitive-closure clustering with full
;;   `theirs' reconstruction, and case-split projection.
;; - Non-intrusive inline suggestion overlays (using (nil, nil) without
;;   `evaporate' for zero-width pure insertions), two-level lookup,
;;   single-source buffer-local registry, automatic hook cleanup, and
;;   six plain `M-x' commands (zero default bindings, zero minor modes).

;;; Code:

(require 'cl-lib)
(require 'seq)
(require 'subr-x)

(declare-function org-fold-folded-p "org-fold" (&optional pos spec-or-alias))
(declare-function org-fold-region "org-fold" (from to flag &optional spec-or-alias))

;;; Leaf Dynamic Guard

(defvar emacs-speech--internal-edit-p nil
  "Non-nil while `emacs-speech' performs programmatic buffer edits.")

;;; Faces

(defface emacs-speech-delete-face
  '((((class color) (min-colors 88) (background light))
     :strike-through t :background "#ffecec" :foreground "#8a1f11")
    (((class color) (min-colors 88) (background dark))
     :strike-through t :background "#4a2222" :foreground "#ffaaaa")
    (t :strike-through t))
  "Face for text proposed to be deleted or replaced by clean suggestions."
  :group 'emacs-speech)

(defface emacs-speech-insert-face
  '((((class color) (min-colors 88) (background light))
     :background "#e6ffed" :foreground "#116329")
    (((class color) (min-colors 88) (background dark))
     :background "#1f4229" :foreground "#8ce99a")
    (t :underline t))
  "Face for newly proposed text in inline suggestion overlays."
  :group 'emacs-speech)

(defface emacs-speech-conflict-face
  '((((class color) (min-colors 88) (background light))
     :strike-through t :background "#fff3cd" :foreground "#7a4f01")
    (((class color) (min-colors 88) (background dark))
     :strike-through t :background "#4d3800" :foreground "#ffd43b")
    (t :underline t :weight bold))
  "Face for conflicting suggestions overlapping manual user edits."
  :group 'emacs-speech)

(defface emacs-speech-conflict-after-face
  '((((class color) (min-colors 88) (background light))
     :background "#fff3cd" :foreground "#7a4f01" :weight semi-bold)
    (((class color) (min-colors 88) (background dark))
     :background "#4d3800" :foreground "#ffd43b" :weight semi-bold)
    (t :weight bold))
  "Face for after-string preview text on conflicting suggestions."
  :group 'emacs-speech)

;;; Data Structures & Buffer-Local Registry

(cl-defstruct (emacs-speech-merge--hunk
               (:constructor emacs-speech-merge--make-hunk))
  beg      ; 0-based char start offset in `ours'
  end      ; 0-based char end offset in `ours' (beg <= end)
  new-text ; replacement string reconstructed from `theirs'
  kind)    ; 'clean-suggestion | 'conflict-suggestion

(cl-defstruct (emacs-speech-merge--record
               (:constructor emacs-speech-merge--make-record))
  seg-id              ; string: "seg-000042"
  revision            ; integer: active suggestion revision
  seg-ov              ; overlay: parent segment overlay
  suggestion-overlays ; list of suggestion overlays
  on-empty-fn)        ; function (seg-id) or nil

(defvar-local emacs-speech-merge--records nil
  "Single-source buffer-local list of active conflict segment records.")

;;; 1. Trilingual Mixed Tokenization (Pure Elisp O(N))

(defsubst emacs-speech-merge--ascii-ident-char-p (ch)
  "Return non-nil if CH is in [A-Za-z0-9_]."
  (or (<= ?A ch ?Z)
      (<= ?a ch ?z)
      (<= ?0 ch ?9)
      (= ch ?_)))

(defun emacs-speech-merge--tokenize (str)
  "Tokenize STR into a vector of [TEXT CHAR-START CHAR-END].
Matches ASCII identifiers `[A-Za-z0-9_]+(?:[-.][A-Za-z0-9_]+)*' as
single tokens; each CJK/Cantonese character, punctuation, and
whitespace character becomes a single-character token."
  (let* ((len (length str))
         (i 0)
         (acc nil))
    (while (< i len)
      (let ((ch (aref str i)))
        (if (emacs-speech-merge--ascii-ident-char-p ch)
            (let ((j (1+ i))
                  (scanning t))
              (while (and scanning (< j len))
                (let ((c (aref str j)))
                  (cond
                   ((emacs-speech-merge--ascii-ident-char-p c)
                    (setq j (1+ j)))
                   ((and (or (= c ?-) (= c ?.))
                         (< (1+ j) len)
                         (emacs-speech-merge--ascii-ident-char-p
                          (aref str (1+ j))))
                    (setq j (+ j 2)))
                   (t
                    (setq scanning nil)))))
              (push (vector (substring str i j) i j) acc)
              (setq i j))
          (push (vector (substring str i (1+ i)) i (1+ i)) acc)
          (setq i (1+ i)))))
    (vconcat (nreverse acc))))

(defsubst emacs-speech-merge--tok-text (toks idx)
  "Return text of token IDX in vector TOKS."
  (aref (aref toks idx) 0))

(defsubst emacs-speech-merge--tok-start (toks idx)
  "Return char-start of token IDX in vector TOKS."
  (aref (aref toks idx) 1))

(defsubst emacs-speech-merge--tok-end (toks idx)
  "Return char-end of token IDX in vector TOKS."
  (aref (aref toks idx) 2))

(defun emacs-speech-merge--whitespace-tok-p (text)
  "Return non-nil if token TEXT consists solely of whitespace."
  (let ((len (length text))
        (i 0)
        (all-ws (> (length text) 0)))
    (while (and all-ws (< i len))
      (let ((c (aref text i)))
        (unless (or (= c ?\s) (= c ?\t) (= c ?\n) (= c ?\r))
          (setq all-ws nil)))
      (setq i (1+ i)))
    all-ws))

;;; 2. Myers O(ND) Diff + Canonical Left-Shift Normalization

(defun emacs-speech-merge--myers-raw (a b)
  "Compute shortest edit script between token vectors A and B.
Returns a list of elemental ops:
  (equal ai bi), (delete ai), or (insert bi)."
  (let* ((na (length a))
         (nb (length b))
         (prefix 0)
         (suffix 0))
    ;; Strip common prefix and suffix for O(1) fast path on unchanged ends.
    (while (and (< prefix na)
                (< prefix nb)
                (equal (emacs-speech-merge--tok-text a prefix)
                       (emacs-speech-merge--tok-text b prefix)))
      (setq prefix (1+ prefix)))
    (while (and (< (+ prefix suffix) na)
                (< (+ prefix suffix) nb)
                (equal (emacs-speech-merge--tok-text a (- na 1 suffix))
                       (emacs-speech-merge--tok-text b (- nb 1 suffix))))
      (setq suffix (1+ suffix)))
    (let* ((n (- na prefix suffix))
           (m (- nb prefix suffix))
           (mid-ops nil))
      (cond
       ((= n 0)
        (dotimes (j m)
          (push (list 'insert (+ prefix j)) mid-ops))
        (setq mid-ops (nreverse mid-ops)))
       ((= m 0)
        (dotimes (i n)
          (push (list 'delete (+ prefix i)) mid-ops))
        (setq mid-ops (nreverse mid-ops)))
       (t
        (let* ((max-d (+ n m))
               (offset max-d)
               (v (make-vector (1+ (* 2 max-d)) 0))
               (trace (make-vector (1+ max-d) nil))
               (found-d nil))
          (cl-loop for d from 0 to max-d
                   until found-d
                   do
                   ;; Snapshot active slice [offset - d .. offset + d] before step d.
                   (let* ((width (1+ (* 2 d)))
                          (snap (make-vector width 0))
                          (base-idx (- offset d)))
                     (dotimes (idx width)
                       (aset snap idx (aref v (+ base-idx idx))))
                     (aset trace d snap))
                   (let ((k (- d)))
                     (while (and (<= k d) (not found-d))
                       (let* ((x (if (or (= k (- d))
                                         (and (/= k d)
                                              (< (aref v (+ offset k -1))
                                                 (aref v (+ offset k 1)))))
                                     (aref v (+ offset k 1))
                                   (1+ (aref v (+ offset k -1)))))
                              (y (- x k)))
                         (while (and (< x n)
                                     (< y m)
                                     (equal (emacs-speech-merge--tok-text a (+ prefix x))
                                            (emacs-speech-merge--tok-text b (+ prefix y))))
                           (setq x (1+ x)
                                 y (1+ y)))
                         (aset v (+ offset k) x)
                         (when (and (>= x n) (>= y m))
                           (setq found-d d)))
                       (setq k (+ k 2)))))
          ;; Backtrack from (n, m) down to d = 0.
          (let ((x n)
                (y m)
                (rev-ops nil))
            (cl-loop for step from found-d downto 1 do
                     (let* ((snap (aref trace step))
                            (k (- x y))
                            (prev-k (if (or (= k (- step))
                                            (and (/= k step)
                                                 (< (aref snap (+ step k -1))
                                                    (aref snap (+ step k 1)))))
                                        (1+ k)
                                      (1- k)))
                            (prev-x (aref snap (+ step prev-k)))
                            (prev-y (- prev-x prev-k)))
                       (while (and (> x prev-x) (> y prev-y))
                         (setq x (1- x)
                               y (1- y))
                         (push (list 'equal (+ prefix x) (+ prefix y)) rev-ops))
                       (if (= x prev-x)
                           (progn
                             (setq y (1- y))
                             (push (list 'insert (+ prefix y)) rev-ops))
                         (setq x (1- x))
                         (push (list 'delete (+ prefix x)) rev-ops))))
            (while (and (> x 0) (> y 0))
              (setq x (1- x)
                    y (1- y))
              (push (list 'equal (+ prefix x) (+ prefix y)) rev-ops))
            (setq mid-ops rev-ops)))))
      ;; Reassemble prefix + middle + suffix in forward order.
      (let ((res nil))
        (dotimes (i prefix)
          (push (list 'equal i i) res))
        (setq res (nconc (nreverse res) mid-ops))
        (let ((tail nil))
          (dotimes (s suffix)
            (push (list 'equal (+ na (- suffix) s) (+ nb (- suffix) s)) tail))
          (nconc res (nreverse tail)))))))

(defun emacs-speech-merge--order-del-before-ins (ops-vec)
  "Within each non-equal span of OPS-VEC, place `delete' before `insert'."
  (let ((len (length ops-vec))
        (i 0))
    (while (< i len)
      (if (eq (car (aref ops-vec i)) 'equal)
          (setq i (1+ i))
        (let ((start i)
              (dels nil)
              (inss nil))
          (while (and (< i len) (not (eq (car (aref ops-vec i)) 'equal)))
            (let ((op (aref ops-vec i)))
              (if (eq (car op) 'delete)
                  (push op dels)
                (push op inss)))
            (setq i (1+ i)))
          (let ((idx start))
            (dolist (d (nreverse dels))
              (aset ops-vec idx d)
              (setq idx (1+ idx)))
            (dolist (ins (nreverse inss))
              (aset ops-vec idx ins)
              (setq idx (1+ idx)))))))))

(defun emacs-speech-merge--canonical-left-shift (a b raw-ops)
  "Normalize RAW-OPS by shifting edits left to the start of repeated token runs.
Handles both single-token stutters (e.g. `我我我觉得') and multi-token
phrase repeats (e.g. `这个这个'), preserving edit-script validity."
  (let* ((ops (vconcat raw-ops))
         (len (length ops))
         (changed t))
    (while changed
      (setq changed nil)
      (emacs-speech-merge--order-del-before-ins ops)
      (let ((i 0))
        (while (< i len)
          (let ((kind (car (aref ops i))))
            (cond
             ((eq kind 'delete)
              (let ((j i))
                (while (and (< j len) (eq (car (aref ops j)) 'delete))
                  (setq j (1+ j)))
                ;; Delete run is ops[i .. j-1].
                (if (and (> i 0) (eq (car (aref ops (1- i))) 'equal))
                    (let* ((eq-op (aref ops (1- i)))
                           (eq-ai (nth 1 eq-op))
                           (eq-bi (nth 2 eq-op))
                           (last-ai (nth 1 (aref ops (1- j))))
                           (first-ai (nth 1 (aref ops i))))
                      (cond
                       ;; Whole-block shift: A[eq-ai] == A[last-ai].
                       ((equal (emacs-speech-merge--tok-text a eq-ai)
                               (emacs-speech-merge--tok-text a last-ai))
                        (let ((k (1- i)))
                          (while (< k (1- j))
                            (aset ops k (list 'delete (+ eq-ai (- k (1- i)))))
                            (setq k (1+ k))))
                        (aset ops (1- j) (list 'equal last-ai eq-bi))
                        (setq changed t)
                        (setq i (max 0 (- i 2))))
                       ;; Prefix split shift: delete run precedes an insert (replacement),
                       ;; and its leading deleted token repeats A[eq-ai].
                       ((and (< j len)
                             (eq (car (aref ops j)) 'insert)
                             (equal (emacs-speech-merge--tok-text a eq-ai)
                                    (emacs-speech-merge--tok-text a first-ai)))
                        (aset ops (1- i) (list 'delete eq-ai))
                        (aset ops i (list 'equal first-ai eq-bi))
                        (setq changed t)
                        (setq i (max 0 (- i 2))))
                       (t
                        (setq i j))))
                  (setq i j))))
             ((eq kind 'insert)
              (let ((j i))
                (while (and (< j len) (eq (car (aref ops j)) 'insert))
                  (setq j (1+ j)))
                ;; Pure insert run (preceded by equal, not delete).
                (if (and (> i 0) (eq (car (aref ops (1- i))) 'equal))
                    (let* ((eq-op (aref ops (1- i)))
                           (eq-ai (nth 1 eq-op))
                           (eq-bi (nth 2 eq-op))
                           (last-bi (nth 1 (aref ops (1- j)))))
                      (if (equal (emacs-speech-merge--tok-text a eq-ai)
                                 (emacs-speech-merge--tok-text b last-bi))
                          (progn
                            (let ((k (1- i)))
                              (while (< k (1- j))
                                (aset ops k (list 'insert (+ eq-bi (- k (1- i)))))
                                (setq k (1+ k))))
                            (aset ops (1- j) (list 'equal eq-ai last-bi))
                            (setq changed t)
                            (setq i (max 0 (- i 2))))
                        (setq i j)))
                  (setq i j))))
             (t
              (setq i (1+ i))))))))
    ops))

(defun emacs-speech-merge--ops-to-hunks (ops-vec)
  "Convert normalized elemental OPS-VEC to (HUNKS . EQ-COUNT).
Each hunk is a vector [B0 B1 O0 O1] of half-open token ranges."
  (let ((len (length ops-vec))
        (i 0)
        (b-pos 0)
        (o-pos 0)
        (eq-count 0)
        (hunks nil))
    (while (< i len)
      (let ((op (aref ops-vec i)))
        (if (eq (car op) 'equal)
            (setq b-pos (1+ b-pos)
                  o-pos (1+ o-pos)
                  eq-count (1+ eq-count)
                  i (1+ i))
          (let ((b0 b-pos)
                (o0 o-pos))
            (while (and (< i len) (not (eq (car (aref ops-vec i)) 'equal)))
              (if (eq (car (aref ops-vec i)) 'delete)
                  (setq b-pos (1+ b-pos))
                (setq o-pos (1+ o-pos)))
              (setq i (1+ i)))
            (push (vector b0 b-pos o0 o-pos) hunks)))))
    (cons (nreverse hunks) eq-count)))

(defun emacs-speech-merge--diff-tokens (a b)
  "Compute canonical left-shifted diff between token vectors A and B.
Returns (HUNKS . EQ-COUNT)."
  (let* ((raw (emacs-speech-merge--myers-raw a b))
         (norm (emacs-speech-merge--canonical-left-shift a b raw)))
    (emacs-speech-merge--ops-to-hunks norm)))

;;; 3. Adjacent Gap Merging, Transitive Closure Clustering & Reconstruction

(defun emacs-speech-merge--gap-mergeable-p (base-toks a0 a1 c0 c1)
  "Return non-nil if unchanged base gap [A1, C0) between ops should be merged.
True when gap <= 1 token, all whitespace, or a repeated-token run
matching an adjacent changed boundary token."
  (let ((gap (- c0 a1)))
    (cond
     ((<= gap 1) t)
     (t
      (let ((all-ws t)
            (all-same t)
            (first-txt (emacs-speech-merge--tok-text base-toks a1))
            (k a1))
        (while (< k c0)
          (let ((txt (emacs-speech-merge--tok-text base-toks k)))
            (unless (emacs-speech-merge--whitespace-tok-p txt)
              (setq all-ws nil))
            (unless (equal txt first-txt)
              (setq all-same nil)))
          (setq k (1+ k)))
        (or all-ws
            (and all-same
                 (or (and (> a1 a0)
                          (equal first-txt
                                 (emacs-speech-merge--tok-text base-toks (1- a1))))
                     (and (< c0 c1)
                          (equal first-txt
                                 (emacs-speech-merge--tok-text base-toks c0)))))))))))

(defun emacs-speech-merge--merge-adjacent-theirs (base-toks ops-theirs)
  "Merge adjacent OPS-THEIRS entries separated by mergeable unchanged gaps."
  (if (null ops-theirs)
      nil
    (let ((merged (list (copy-sequence (car ops-theirs)))))
      (dolist (op (cdr ops-theirs))
        (let ((prev (car merged)))
          (if (emacs-speech-merge--gap-mergeable-p
               base-toks (aref prev 0) (aref prev 1) (aref op 0) (aref op 1))
              (progn
                (aset prev 1 (aref op 1))
                (aset prev 3 (aref op 3)))
            (push (copy-sequence op) merged))))
      (nreverse merged))))

(defun emacs-speech-merge--ops-interact-p (item-x item-y base-toks ours-toks theirs-toks)
  "Return non-nil if tagged edit ops ITEM-X and ITEM-Y overlap or contact.
Each item is (SOURCE . [B0 B1 O0 O1]) where SOURCE is `ours' or `theirs'.
Preserves non-repeated pure insertions at outer boundaries of non-empty edits."
  (let* ((sx (car item-x))
         (ox (cdr item-x))
         (sy (car item-y))
         (oy (cdr item-y))
         (xb0 (aref ox 0)) (xb1 (aref ox 1))
         (xo0 (aref ox 2)) (xo1 (aref ox 3))
         (yb0 (aref oy 0)) (yb1 (aref oy 1))
         (yo0 (aref oy 2)) (yo1 (aref oy 3))
         (x-pt (= xb0 xb1))
         (y-pt (= yb0 yb1)))
    (cond
     ;; Both point insertions: interact iff same point.
     ((and x-pt y-pt)
      (= xb0 yb0))
     ;; Both non-empty: overlap or touching inside identical repeated base token run.
     ((and (not x-pt) (not y-pt))
      (or (and (< xb0 yb1) (< yb0 xb1))
          (and (= xb1 yb0)
               (equal (emacs-speech-merge--tok-text base-toks (1- xb1))
                      (emacs-speech-merge--tok-text base-toks yb0)))
          (and (= yb1 xb0)
               (equal (emacs-speech-merge--tok-text base-toks (1- yb1))
                      (emacs-speech-merge--tok-text base-toks xb0)))))
     ;; One point insertion and one non-empty edit.
     (t
      (let* ((k   (if x-pt xb0 yb0))
             (po0 (if x-pt xo0 yo0))
             (po1 (if x-pt xo1 yo1))
             (p-toks (if (eq (if x-pt sx sy) 'ours) ours-toks theirs-toks))
             (nb0 (if x-pt yb0 xb0))
             (nb1 (if x-pt yb1 xb1)))
        (or (and (< nb0 k) (< k nb1))
            (and (= k nb1)
                 (< po0 po1)
                 (equal (emacs-speech-merge--tok-text p-toks po0)
                        (emacs-speech-merge--tok-text base-toks (1- nb1))))
            (and (= k nb0)
                 (< po0 po1)
                 (equal (emacs-speech-merge--tok-text p-toks (1- po1))
                        (emacs-speech-merge--tok-text base-toks nb0)))))))))

(defun emacs-speech-merge--cluster-ops (base-toks ours-toks theirs-toks ops-ours ops-theirs)
  "Compute transitive-closure clusters of OPS-THEIRS and OPS-OURS.
Returns sorted disjoint clusters containing at least one `theirs' op.
Each cluster is a plist (:u0 :u1 :has-ours :items)."
  (let* ((items (vconcat
                 (mapcar (lambda (op) (cons 'theirs op)) ops-theirs)
                 (mapcar (lambda (op) (cons 'ours op)) ops-ours)))
         (cnt (length items))
         (parent (make-vector cnt 0)))
    (dotimes (i cnt) (aset parent i i))
    (cl-labels ((find (x)
                  (while (/= (aref parent x) x)
                    (aset parent x (aref parent (aref parent x)))
                    (setq x (aref parent x)))
                  x)
                (unite (x y)
                  (let ((rx (find x))
                        (ry (find y)))
                    (unless (= rx ry)
                      (aset parent ry rx)))))
      ;; Step 1: Direct interaction edges.
      (dotimes (i cnt)
        (let ((xi (aref items i)))
          (cl-loop for j from (1+ i) below cnt do
                   (when (emacs-speech-merge--ops-interact-p
                          xi (aref items j) base-toks ours-toks theirs-toks)
                     (unite i j)))))
      ;; Step 2: Bounding-box closure until fixpoint so cluster intervals
      ;; are strictly disjoint.
      (let ((merged-any t))
        (while merged-any
          (setq merged-any nil)
          (let ((boxes (make-hash-table :test 'eql)))
            (dotimes (i cnt)
              (let* ((r (find i))
                     (op (cdr (aref items i)))
                     (b0 (aref op 0))
                     (b1 (aref op 1))
                     (cur (gethash r boxes)))
                (if cur
                    (progn
                      (when (< b0 (car cur)) (setcar cur b0))
                      (when (> b1 (cdr cur)) (setcdr cur b1)))
                  (puthash r (cons b0 b1) boxes))))
            (let ((roots nil))
              (maphash (lambda (r box) (push (cons r box) roots)) boxes)
              (setq roots
                    (sort roots
                          (lambda (x y)
                            (or (< (cadr x) (cadr y))
                                (and (= (cadr x) (cadr y))
                                     (< (cddr x) (cddr y)))))))
              (let ((prev nil))
                (dolist (cur roots)
                  (when prev
                    (let* ((r1 (car prev))
                           (a0 (cadr prev)) (a1 (cddr prev))
                           (r2 (car cur))
                           (b0 (cadr cur)) (b1 (cddr cur))
                           (p1 (= a0 a1))
                           (p2 (= b0 b1)))
                      (when (cond
                             ((and p1 p2) (= a0 b0))
                             ((and (not p1) (not p2)) (< b0 a1))
                             (p1 (and (< b0 a0) (< a0 b1)))
                             (p2 (and (< a0 b0) (< b0 a1))))
                        (unite r1 r2)
                        (setq merged-any t))))
                  (setq prev cur)))))))
      ;; Step 3: Gather components that contain at least one `theirs' op.
      (let ((groups (make-hash-table :test 'eql))
            (clusters nil))
        (dotimes (i cnt)
          (let ((r (find i)))
            (push (aref items i) (gethash r groups))))
        (maphash
         (lambda (_r grp-items)
           (let ((has-theirs nil)
                 (has-ours nil)
                 (u0 nil)
                 (u1 nil))
             (dolist (it grp-items)
               (if (eq (car it) 'theirs)
                   (setq has-theirs t)
                 (setq has-ours t))
               (let ((b0 (aref (cdr it) 0))
                     (b1 (aref (cdr it) 1)))
                 (setq u0 (if u0 (min u0 b0) b0)
                       u1 (if u1 (max u1 b1) b1))))
             (when has-theirs
               (push (list :u0 u0 :u1 u1 :has-ours has-ours :items grp-items)
                     clusters))))
         groups)
        (sort clusters
              (lambda (x y)
                (or (< (plist-get x :u0) (plist-get y :u0))
                    (and (= (plist-get x :u0) (plist-get y :u0))
                         (< (plist-get x :u1) (plist-get y :u1))))))))))

(defun emacs-speech-merge--build-boundary-maps (n-base ops)
  "Build token-index boundary maps (LEFT . RIGHT) of length (1+ N-BASE).
LEFT[k] is left of any pure insertion at base index k;
RIGHT[k] is right of any pure insertion at base index k."
  (let ((left (make-vector (1+ n-base) 0))
        (right (make-vector (1+ n-base) 0))
        (b 0)
        (o 0)
        (last-pure-ins-b -1))
    (dolist (op ops)
      (let ((b0 (aref op 0))
            (b1 (aref op 1))
            (o0 (aref op 2))
            (o1 (aref op 3)))
        ;; Unchanged span [b .. b0).
        (while (< b b0)
          (unless (= b last-pure-ins-b)
            (aset left b o)
            (aset right b o))
          (setq b (1+ b)
                o (1+ o)))
        (if (= b0 b1)
            ;; Pure insertion at b0: base[b0] is not yet consumed.
            (progn
              (aset left b0 o0)
              (aset right b0 o1)
              (setq o o1
                    last-pure-ins-b b0))
          ;; Non-empty op [b0 .. b1) -> [o0 .. o1).
          (aset left b0 o0)
          (aset right b0 o0)
          (let ((k (1+ b0)))
            (while (< k b1)
              (aset left k o0)
              (aset right k o1)
              (setq k (1+ k))))
          (setq b b1
                o o1))))
    ;; Tail unchanged span [b .. n-base].
    (while (<= b n-base)
      (unless (= b last-pure-ins-b)
        (aset left b o)
        (aset right b o))
      (setq b (1+ b)
            o (1+ o)))
    (cons left right)))

(defun emacs-speech-merge--tok-idx-to-char (toks str idx)
  "Convert token boundary IDX (0..len(TOKS)) to char offset in STR."
  (let ((m (length toks)))
    (cond
     ((<= idx 0) 0)
     ((>= idx m) (length str))
     (t (emacs-speech-merge--tok-start toks idx)))))

(defun emacs-speech-merge--cluster-has-pure-ins-at-p (items source k)
  "Return non-nil if cluster ITEMS contains a SOURCE pure insertion at base K."
  (cl-some (lambda (it)
             (and (eq (car it) source)
                  (= (aref (cdr it) 0) k)
                  (= (aref (cdr it) 1) k)
                  (< (aref (cdr it) 2) (aref (cdr it) 3))))
           items))

(defun emacs-speech-merge-compute-hunks (base ours theirs)
  "Compute deterministic 3-way suggestion hunks for (BASE OURS THEIRS).
Returns a list of `emacs-speech-merge--hunk' structs with 0-based
character offsets into OURS."
  (cond
   ;; Same-edit cancellation at segment level.
   ((equal ours theirs)
    nil)
   (t
    (let* ((base-toks (emacs-speech-merge--tokenize base))
           (ours-toks (emacs-speech-merge--tokenize ours))
           (theirs-toks (emacs-speech-merge--tokenize theirs))
           (n-base (length base-toks))
           (n-ours (length ours-toks))
           (n-theirs (length theirs-toks)))
      ;; >400 token safeguard -> single segment hunk.
      (if (or (> n-base 400) (> n-ours 400) (> n-theirs 400))
          (list (emacs-speech-merge--make-hunk
                 :beg 0 :end (length ours)
                 :new-text theirs
                 :kind 'conflict-suggestion))
        (let* ((diff-ours (emacs-speech-merge--diff-tokens base-toks ours-toks))
               (ops-ours (car diff-ours))
               (eq-ours (cdr diff-ours))
               (denom (max n-base n-ours))
               (change-ratio (if (= denom 0) 0.0
                               (/ (float (- denom eq-ours)) (float denom)))))
          ;; >60% user rewrite -> single reviewable segment hunk.
          (if (> change-ratio 0.6)
              (list (emacs-speech-merge--make-hunk
                     :beg 0 :end (length ours)
                     :new-text theirs
                     :kind 'conflict-suggestion))
            (let* ((diff-theirs (emacs-speech-merge--diff-tokens base-toks theirs-toks))
                   (raw-ops-theirs (car diff-theirs))
                   (merged-theirs (emacs-speech-merge--merge-adjacent-theirs
                                   base-toks raw-ops-theirs))
                   (clusters (emacs-speech-merge--cluster-ops
                              base-toks ours-toks theirs-toks
                              ops-ours merged-theirs))
                   (o-maps (emacs-speech-merge--build-boundary-maps n-base ops-ours))
                   (o-left (car o-maps))
                   (o-right (cdr o-maps))
                   ;; Build `theirs' boundary maps from `merged-theirs' (the exact op
                   ;; list passed to `cluster-ops') so leading/trailing pure insertions
                   ;; folded into a merged op keep their full [t0, t1) slice.
                   (t-maps (emacs-speech-merge--build-boundary-maps n-base merged-theirs))
                   (t-left (car t-maps))
                   (t-right (cdr t-maps))
                   (hunks nil))
              (dolist (cl clusters)
                (let* ((u0 (plist-get cl :u0))
                       (u1 (plist-get cl :u1))
                       (has-ours (plist-get cl :has-ours))
                       (items (plist-get cl :items))
                       (kind (if has-ours 'conflict-suggestion 'clean-suggestion))
                       ;; Reconstruct new_text strictly from full theirs slice over [u0, u1).
                       (has-t-ins-u0 (emacs-speech-merge--cluster-has-pure-ins-at-p
                                      items 'theirs u0))
                       (has-t-ins-u1 (emacs-speech-merge--cluster-has-pure-ins-at-p
                                      items 'theirs u1))
                       (t-start (if (or (= u0 u1) has-t-ins-u0)
                                    (aref t-left u0)
                                  (aref t-right u0)))
                       (t-end (if (or (= u0 u1) has-t-ins-u1)
                                  (aref t-right u1)
                                (aref t-left u1)))
                       (new-text
                        (if (>= t-start t-end)
                            ""
                          (substring theirs
                                     (emacs-speech-merge--tok-start theirs-toks t-start)
                                     (emacs-speech-merge--tok-end theirs-toks (1- t-end)))))
                       ;; Project [u0, u1) onto `ours' char offsets.
                       (buf-beg nil)
                       (buf-end nil))
                  (cond
                   ;; Case A: u0 < u1.
                   ((< u0 u1)
                    (let ((has-o-ins-u0 (emacs-speech-merge--cluster-has-pure-ins-at-p
                                         items 'ours u0))
                          (has-o-ins-u1 (emacs-speech-merge--cluster-has-pure-ins-at-p
                                         items 'ours u1)))
                      (setq buf-beg (emacs-speech-merge--tok-idx-to-char
                                     ours-toks ours
                                     (if has-o-ins-u0 (aref o-left u0) (aref o-right u0)))
                            buf-end (emacs-speech-merge--tok-idx-to-char
                                     ours-toks ours
                                     (if has-o-ins-u1 (aref o-right u1) (aref o-left u1))))))
                   ;; Case B: u0 == u1 and clean suggestion (zero-width pure insert).
                   ((eq kind 'clean-suggestion)
                    (let ((off (emacs-speech-merge--tok-idx-to-char
                                ours-toks ours (aref o-right u0))))
                      (setq buf-beg off
                            buf-end off)))
                   ;; Case C: u0 == u1 and conflict suggestion (same-point insertion).
                   (t
                    (let* ((ins-l (emacs-speech-merge--tok-idx-to-char
                                   ours-toks ours (aref o-left u0)))
                           (ins-r (emacs-speech-merge--tok-idx-to-char
                                   ours-toks ours (aref o-right u0)))
                           (user-ins (substring ours ins-l ins-r)))
                      (if (and (emacs-speech-merge--whitespace-tok-p user-ins)
                               (not (equal user-ins new-text)))
                          ;; Preserve user's manual line break / whitespace; suggest zero-width
                          ;; insertion at ins_l (before the newline/whitespace).
                          (setq buf-beg ins-l
                                buf-end ins-l)
                        ;; Substantive text inserted by user (or identical whitespace that
                        ;; cancels out below): strictly forward [ins_l, ins_r).
                        (setq buf-beg ins-l
                              buf-end ins-r)))))
                  ;; Same-edit cancellation per hunk.
                  (unless (equal (substring ours buf-beg buf-end) new-text)
                    (push (emacs-speech-merge--make-hunk
                           :beg buf-beg :end buf-end
                           :new-text new-text :kind kind)
                          hunks))))
              (nreverse hunks)))))))))

;;; 4. Overlay Mounting, Registry & Automatic Hook Cleanup

(defun emacs-speech-merge--maybe-remove-hooks ()
  "Remove buffer-local hooks when `emacs-speech-merge--records' is empty."
  (when (null emacs-speech-merge--records)
    (remove-hook 'after-change-functions #'emacs-speech-merge--after-change t)
    (remove-hook 'change-major-mode-hook #'emacs-speech-merge--clear-all t)))

(defun emacs-speech-merge--finalize-record (rec)
  "Delete parent seg-ov of REC, remove REC from registry, and notify callback."
  (let ((seg-ov (emacs-speech-merge--record-seg-ov rec))
        (seg-id (emacs-speech-merge--record-seg-id rec))
        (on-empty (emacs-speech-merge--record-on-empty-fn rec)))
    (dolist (ov (emacs-speech-merge--record-suggestion-overlays rec))
      (when (overlay-buffer ov)
        (delete-overlay ov)))
    (setf (emacs-speech-merge--record-suggestion-overlays rec) nil)
    (when (and seg-ov (overlay-buffer seg-ov))
      (let ((ov-buf (overlay-buffer seg-ov)))
        (overlay-put seg-ov 'emacs-speech-resolved t)
        (overlay-put seg-ov 'emacs-speech-final-text
                     (with-current-buffer ov-buf
                       (save-restriction
                         (widen)
                         (string-trim
                          (buffer-substring-no-properties
                           (overlay-start seg-ov) (overlay-end seg-ov)))))))
      (delete-overlay seg-ov))
    (setq emacs-speech-merge--records (delq rec emacs-speech-merge--records))
    (when on-empty
      (ignore-errors (funcall on-empty seg-id)))
    (emacs-speech-merge--maybe-remove-hooks)))

(defun emacs-speech-merge--prune-record (rec)
  "Drop dead suggestion overlays from REC and finalize REC if none remain."
  (let ((seg-ov (emacs-speech-merge--record-seg-ov rec)))
    (if (not (and seg-ov (overlay-buffer seg-ov)))
        (emacs-speech-merge--finalize-record rec)
      (let ((alive (cl-remove-if-not #'overlay-buffer
                                     (emacs-speech-merge--record-suggestion-overlays rec))))
        (setf (emacs-speech-merge--record-suggestion-overlays rec) alive)
        (when (null alive)
          (emacs-speech-merge--finalize-record rec))))))

(defun emacs-speech-merge--on-suggestion-modified (ov after _beg _end &optional _len)
  "Delete suggestion OV on manual user edits (never during internal edits)."
  (when (and after
             (not emacs-speech--internal-edit-p)
             (overlay-buffer ov))
    (delete-overlay ov)))

(defun emacs-speech-merge--after-change (_beg _end _len)
  "Sweep evaporated or deleted overlays from buffer-local registry."
  (when (and (not emacs-speech--internal-edit-p)
             emacs-speech-merge--records)
    (dolist (rec (copy-sequence emacs-speech-merge--records))
      (emacs-speech-merge--prune-record rec))
    (emacs-speech-merge--maybe-remove-hooks)))

(defun emacs-speech-merge--clear-all ()
  "Clear all pending conflict suggestions in the current buffer."
  (when emacs-speech-merge--records
    (dolist (rec (copy-sequence emacs-speech-merge--records))
      (emacs-speech-merge--finalize-record rec))
    (setq emacs-speech-merge--records nil))
  (emacs-speech-merge--maybe-remove-hooks))

(defun emacs-speech-merge--find-record (seg-id)
  "Return the buffer-local merge record matching SEG-ID, or nil."
  (cl-find-if (lambda (r) (equal (emacs-speech-merge--record-seg-id r) seg-id))
              emacs-speech-merge--records))

(defun emacs-speech-merge-cleanup-segment (buffer seg-id)
  "Delete all child suggestion overlays and registry record for SEG-ID in BUFFER.
Leaves the parent `seg-ov' intact for the caller to manage or delete.
Invokes the record's `on-empty-fn' and removes buffer-local hooks when
the registry becomes empty.  Returns non-nil if a record was cleaned."
  (when (buffer-live-p buffer)
    (with-current-buffer buffer
      (let ((rec (emacs-speech-merge--find-record seg-id)))
        (when rec
          (let ((on-empty (emacs-speech-merge--record-on-empty-fn rec)))
            (dolist (ov (emacs-speech-merge--record-suggestion-overlays rec))
              (when (overlay-buffer ov)
                (delete-overlay ov)))
            (setf (emacs-speech-merge--record-suggestion-overlays rec) nil)
            (setq emacs-speech-merge--records
                  (delq rec emacs-speech-merge--records))
            (when on-empty
              (ignore-errors (funcall on-empty seg-id)))
            (emacs-speech-merge--maybe-remove-hooks)
            t))))))

(cl-defun emacs-speech-merge-mount-conflict (seg-ov seg-id revision base ours theirs &optional on-empty-fn)
  "Compute and mount inline conflict suggestions for SEG-ID on SEG-OV.
Must be called with the target buffer current.  If an older record
for SEG-ID exists, its suggestion overlays are deleted before mounting.
Returns the list of mounted suggestion overlays, or nil if none."
  (let ((existing (emacs-speech-merge--find-record seg-id)))
    (when (and existing (<= revision (emacs-speech-merge--record-revision existing)))
      (cl-return-from emacs-speech-merge-mount-conflict nil))
    (when existing
      ;; Higher revision replaces existing suggestions without deleting seg-ov.
      (dolist (ov (emacs-speech-merge--record-suggestion-overlays existing))
        (when (overlay-buffer ov)
          (delete-overlay ov)))
      (setq emacs-speech-merge--records
            (delq existing emacs-speech-merge--records))))
  (let ((hunks (emacs-speech-merge-compute-hunks base ours theirs)))
    (if (null hunks)
        (progn
          (when (and seg-ov (overlay-buffer seg-ov))
            (let ((ov-buf (overlay-buffer seg-ov)))
              (overlay-put seg-ov 'emacs-speech-resolved t)
              (overlay-put seg-ov 'emacs-speech-final-text
                           (with-current-buffer ov-buf
                             (save-restriction
                               (widen)
                               (string-trim
                                (buffer-substring-no-properties
                                 (overlay-start seg-ov) (overlay-end seg-ov)))))))
            (delete-overlay seg-ov))
          (when on-empty-fn
            (funcall on-empty-fn seg-id))
          (emacs-speech-merge--maybe-remove-hooks)
          nil)
      (let ((mounted nil)
            (buf (current-buffer)))
        (save-restriction
          (widen)
          (let ((seg-start (overlay-start seg-ov)))
            (dolist (h hunks)
              (let* ((buf-beg (+ seg-start (emacs-speech-merge--hunk-beg h)))
                     (buf-end (+ seg-start (emacs-speech-merge--hunk-end h)))
                     (new-text (emacs-speech-merge--hunk-new-text h))
                     (kind (emacs-speech-merge--hunk-kind h))
                     (conflict-p (eq kind 'conflict-suggestion))
                     (ov nil))
                (if (= buf-beg buf-end)
                    ;; Zero-width pure insertion: (nil, nil), NO evaporate, explicit pure-insert.
                    (progn
                      (setq ov (make-overlay buf-beg buf-beg buf nil nil))
                      (overlay-put ov 'priority '(nil . 20))
                      (overlay-put ov 'emacs-speech-suggestion-p t)
                      (overlay-put ov 'emacs-speech-pure-insert t)
                      (overlay-put ov 'emacs-speech-hunk-kind kind)
                      (overlay-put ov 'emacs-speech-new-text new-text)
                      (overlay-put ov 'emacs-speech-seg-id seg-id)
                      (overlay-put ov 'after-string
                                   (propertize
                                    (concat " +" new-text)
                                    'face (if conflict-p
                                              'emacs-speech-conflict-after-face
                                            'emacs-speech-insert-face)))
                      (overlay-put ov 'insert-in-front-hooks
                                   (list #'emacs-speech-merge--on-suggestion-modified))
                      (overlay-put ov 'insert-behind-hooks
                                   (list #'emacs-speech-merge--on-suggestion-modified))
                      (overlay-put ov 'modification-hooks
                                   (list #'emacs-speech-merge--on-suggestion-modified)))
                  ;; Non-zero-width replacement or deletion: (t, nil), evaporate=t.
                  (setq ov (make-overlay buf-beg buf-end buf t nil))
                  (overlay-put ov 'evaporate t)
                  (overlay-put ov 'priority '(nil . 20))
                  (overlay-put ov 'emacs-speech-suggestion-p t)
                  (overlay-put ov 'emacs-speech-hunk-kind kind)
                  (overlay-put ov 'emacs-speech-new-text new-text)
                  (overlay-put ov 'emacs-speech-seg-id seg-id)
                  (overlay-put ov 'face (if conflict-p
                                            'emacs-speech-conflict-face
                                          'emacs-speech-delete-face))
                  (overlay-put ov 'after-string
                               (propertize
                                (if (string-empty-p new-text)
                                    " [删]"
                                  (concat " → " new-text))
                                'face (cond
                                       (conflict-p 'emacs-speech-conflict-after-face)
                                       ((string-empty-p new-text) 'emacs-speech-delete-face)
                                       (t 'emacs-speech-insert-face))))
                  (overlay-put ov 'modification-hooks
                               (list #'emacs-speech-merge--on-suggestion-modified)))
                (push ov mounted)))))
        (setq mounted (nreverse mounted))
        (push (emacs-speech-merge--make-record
               :seg-id seg-id
               :revision revision
               :seg-ov seg-ov
               :suggestion-overlays mounted
               :on-empty-fn on-empty-fn)
              emacs-speech-merge--records)
        (add-hook 'after-change-functions #'emacs-speech-merge--after-change nil t)
        (add-hook 'change-major-mode-hook #'emacs-speech-merge--clear-all nil t)
        mounted))))

;;; 5. Two-Level Overlay Lookup & Six Plain M-x Commands

(defun emacs-speech-merge--suggestion-at-point ()
  "Locate suggestion overlay at point using two-level union lookup.
Level 1: deduplicated union of `(overlays-in p p)' and `(overlays-at p)'.
Level 2 (fallback when Level 1 is empty and p > point-min):
`(overlays-at (1- p))' matching non-zero-width suggestions ending at p."
  (let* ((p (point))
         (level1 nil))
    ;; Level 1: (overlays-in p p) U (overlays-at p).
    (dolist (ov (overlays-in p p))
      (when (overlay-get ov 'emacs-speech-suggestion-p)
        (cl-pushnew ov level1 :test #'eq)))
    (dolist (ov (overlays-at p))
      (when (overlay-get ov 'emacs-speech-suggestion-p)
        (cl-pushnew ov level1 :test #'eq)))
    (cond
     (level1
      ;; Deterministic pick: prefer pure-insert at p, then earliest start / smallest span.
      (car (sort level1
                 (lambda (a b)
                   (let ((pa (and (overlay-get a 'emacs-speech-pure-insert) t))
                         (pb (and (overlay-get b 'emacs-speech-pure-insert) t)))
                     (cond
                      ((and pa (not pb)) t)
                      ((and pb (not pa)) nil)
                      ((/= (overlay-start a) (overlay-start b))
                       (< (overlay-start a) (overlay-start b)))
                      (t (< (overlay-end a) (overlay-end b)))))))))
     ;; Level 2 fallback: non-zero-width suggestion ending right at p.
     ((> p (point-min))
      (cl-find-if
       (lambda (ov)
         (and (overlay-get ov 'emacs-speech-suggestion-p)
              (not (overlay-get ov 'emacs-speech-pure-insert))
              (= (overlay-end ov) p)))
       (overlays-at (1- p))))
     (t nil))))

(defun emacs-speech-merge--record-at-point ()
  "Locate active conflict segment record at point."
  (let ((sugg (emacs-speech-merge--suggestion-at-point)))
    (if sugg
        (emacs-speech-merge--find-record (overlay-get sugg 'emacs-speech-seg-id))
      (let* ((p (point))
             (cand-ovs (append (overlays-at p)
                               (when (> p (point-min))
                                 (overlays-at (1- p))))))
        (cl-loop for ov in cand-ovs
                 for sid = (overlay-get ov 'emacs-speech-segment-id)
                 for rec = (and sid (emacs-speech-merge--find-record sid))
                 when rec return rec)))))

(defun emacs-speech-merge--apply-one-overlay (ov seg-ov)
  "Apply suggestion OV in the current buffer while preserving SEG-OV bounds.
Must be called with `emacs-speech--internal-edit-p' bound to t.
Returns non-nil if the edit succeeded and OV was deleted."
  (when (eq (overlay-buffer ov) (current-buffer))
    (let* ((pure-insert-p (overlay-get ov 'emacs-speech-pure-insert))
           (new-text (or (overlay-get ov 'emacs-speech-new-text) ""))
           (beg (overlay-start ov))
           (end (overlay-end ov))
           (seg-live (and seg-ov (eq (overlay-buffer seg-ov) (current-buffer))))
           (m-seg-beg (when seg-live (copy-marker (overlay-start seg-ov) nil)))
           (m-seg-end (when seg-live (copy-marker (overlay-end seg-ov) t)))
           (was-evap (when seg-live (overlay-get seg-ov 'evaporate)))
           (in-org (derived-mode-p 'org-mode))
           (was-folded (and in-org (fboundp 'org-fold-folded-p)
                            (or (org-fold-folded-p beg)
                                (and (> beg (point-min))
                                     (org-fold-folded-p (1- beg))))))
           (applied-ok nil))
      (unwind-protect
          (condition-case err
              (progn
                (when seg-live
                  (overlay-put seg-ov 'evaporate nil))
                (if pure-insert-p
                    ;; Pure insertion: point insert ONLY, never delete-region.
                    (save-excursion
                      (goto-char beg)
                      (let ((ins-beg (point)))
                        (insert new-text)
                        (when (and was-folded (< ins-beg (point)))
                          (org-fold-region ins-beg (point) t was-folded))))
                  ;; Non-zero-width replacement/deletion via C replace-region-contents
                  ;; so adjacent (nil, nil) overlays never shift backward or swallow text.
                  (let ((m-beg (copy-marker beg nil))
                        (m-end (copy-marker end t)))
                    (unwind-protect
                        (progn
                          (replace-region-contents beg end new-text)
                          (when (and was-folded (< (marker-position m-beg)
                                                   (marker-position m-end)))
                            (org-fold-region (marker-position m-beg)
                                             (marker-position m-end)
                                             t was-folded)))
                      (set-marker m-beg nil)
                      (set-marker m-end nil))))
                ;; Only delete suggestion overlay AFTER write succeeds.
                (when (overlay-buffer ov)
                  (delete-overlay ov))
                (setq applied-ok t))
            ((buffer-read-only text-read-only)
             (message "emacs-speech: 目标区域只读，无法应用建议 (%s)"
                      (error-message-string err))))
        (when (and seg-live (overlay-buffer seg-ov))
          (let ((sb (marker-position m-seg-beg))
                (se (marker-position m-seg-end)))
            (if (< sb se)
                (progn
                  (move-overlay seg-ov sb se)
                  (when was-evap
                    (overlay-put seg-ov 'evaporate t)))
              (when was-evap
                (overlay-put seg-ov 'evaporate t)))))
        (when m-seg-beg (set-marker m-seg-beg nil))
        (when m-seg-end (set-marker m-seg-end nil)))
      applied-ok)))

;;;###autoload
(defun emacs-speech-accept-hunk ()
  "Accept the inline correction suggestion at point."
  (interactive)
  (let ((ov (emacs-speech-merge--suggestion-at-point)))
    (unless ov
      (user-error "emacs-speech: 当前光标处没有待处理的纠正建议"))
    (let* ((seg-id (overlay-get ov 'emacs-speech-seg-id))
           (rec (emacs-speech-merge--find-record seg-id))
           (seg-ov (and rec (emacs-speech-merge--record-seg-ov rec)))
           (emacs-speech--internal-edit-p t)
           (ok nil))
      (save-restriction
        (widen)
        (unwind-protect
            (progn
              (undo-boundary)
              (with-undo-amalgamate
                (setq ok (emacs-speech-merge--apply-one-overlay ov seg-ov))))
          (undo-boundary)))
      (when (and ok rec)
        (emacs-speech-merge--prune-record rec)))))

;;;###autoload
(defun emacs-speech-reject-hunk ()
  "Reject and remove the inline correction suggestion at point."
  (interactive)
  (let ((ov (emacs-speech-merge--suggestion-at-point)))
    (unless ov
      (user-error "emacs-speech: 当前光标处没有待处理的纠正建议"))
    (let* ((seg-id (overlay-get ov 'emacs-speech-seg-id))
           (rec (emacs-speech-merge--find-record seg-id)))
      (when (overlay-buffer ov)
        (delete-overlay ov))
      (when rec
        (emacs-speech-merge--prune-record rec)))))

;;;###autoload
(defun emacs-speech-accept-clean-hunks ()
  "Accept all non-conflicting suggestions in the conflict segment at point."
  (interactive)
  (let ((rec (emacs-speech-merge--record-at-point)))
    (unless rec
      (user-error "emacs-speech: 当前光标处没有待处理的冲突段落"))
    (let* ((seg-ov (emacs-speech-merge--record-seg-ov rec))
           (clean-ovs
            (sort
             (cl-remove-if-not
              (lambda (ov)
                (and (eq (overlay-buffer ov) (current-buffer))
                     (eq (overlay-get ov 'emacs-speech-hunk-kind) 'clean-suggestion)))
              (emacs-speech-merge--record-suggestion-overlays rec))
             (lambda (a b)
               (or (> (overlay-start a) (overlay-start b))
                   (and (= (overlay-start a) (overlay-start b))
                        (> (overlay-end a) (overlay-end b))))))))
      (if (null clean-ovs)
          (message "emacs-speech: 当前段落没有可一键接受的无冲突建议")
        (let ((emacs-speech--internal-edit-p t))
          (save-restriction
            (widen)
            (unwind-protect
                (progn
                  (undo-boundary)
                  (with-undo-amalgamate
                    (dolist (ov clean-ovs)
                      (emacs-speech-merge--apply-one-overlay ov seg-ov))))
              (undo-boundary))))
        (emacs-speech-merge--prune-record rec)))))

;;;###autoload
(defun emacs-speech-reject-segment ()
  "Reject all pending suggestions in the conflict segment at point."
  (interactive)
  (let ((rec (emacs-speech-merge--record-at-point)))
    (unless rec
      (user-error "emacs-speech: 当前光标处没有待处理的冲突段落"))
    (emacs-speech-merge--finalize-record rec)))

(defun emacs-speech-merge--all-suggestions-sorted ()
  "Return all live suggestion overlays in current buffer sorted by start."
  (sort
   (cl-remove-if-not
    (lambda (ov) (overlay-get ov 'emacs-speech-suggestion-p))
    (overlays-in (point-min) (point-max)))
   (lambda (a b)
     (or (< (overlay-start a) (overlay-start b))
         (and (= (overlay-start a) (overlay-start b))
              (< (overlay-end a) (overlay-end b)))))))

;;;###autoload
(defun emacs-speech-next-hunk ()
  "Move point to the start of the next pending suggestion in the current buffer."
  (interactive)
  (let* ((p (point))
         (next (cl-find-if (lambda (ov) (> (overlay-start ov) p))
                           (emacs-speech-merge--all-suggestions-sorted))))
    (if next
        (goto-char (overlay-start next))
      (message "emacs-speech: 后面没有更多待处理建议"))))

;;;###autoload
(defun emacs-speech-prev-hunk ()
  "Move point to the start of the previous pending suggestion in buffer."
  (interactive)
  (let* ((p (point))
         (prev (cl-find-if (lambda (ov) (< (overlay-start ov) p))
                           (nreverse (emacs-speech-merge--all-suggestions-sorted)))))
    (if prev
        (goto-char (overlay-start prev))
      (message "emacs-speech: 前面没有更多待处理建议"))))

(provide 'emacs-speech-merge)
;;; emacs-speech-merge.el ends here
