# Annotating primary cilia and nuclei

Follow the [source installation instructions](README.md#install-from-source).
In the same Python environment, open the Workbench with

```bash
napari -w ciliascope "CiliaSCOPE Workbench"
```

This package includes no trained weights. To annotate by hand, open an
image in step 1 and go straight to step 3. You can save, finalize and
export manually drawn masks for measurement or training.


### First launch

- **Workspace.** Before any image opens, the **Load images** tab asks where
  CiliaSCOPE keeps its working files: **Use this folder** accepts the folder
  offered, **Choose another folder…** picks a different one. Keep it outside
  cloud-synced folders. You can change it later in **Settings** with
  **Choose workspace...**.
- **Your annotator name.** In **Settings › Annotator identity**, type a
  name in **Annotator**. Choose it yourself, and keep it the same on every
  computer and for every image you annotate: it is recorded with each
  annotation so results trace back to who made them, and so training can
  hold one annotator's images out. Use a real name or a stable handle,
  never a placeholder such as "unknown"; finalizing and exporting refuse to
  run without one. The name is kept in your user preferences, so people
  sharing a computer should use separate OS logins.

---

## Annotate an image

### 1. Open images (Load images tab)

Click **New run…**. A run is one folder of images with the masks and
measurements made from it. In the dialog, **Choose folder…** picks the
image folder, **Run name** is required, and **Naming convention** says how
file names map to channels (**Detect from filenames** tries every
convention you have).
Click **Start run**. **Load prior run…** reopens a run this workspace
already holds; **Other ways to open…** opens individual image files
(**Open image files…**) or a saved package (**Reopen package…**).

Then check the image before drawing:

- **Channels.** Each channel row shows its stain, and the tag beside the
  channel's file says where that stain came from (**from file name**,
  **from file metadata**, **from your pattern**, **set by you**). A naming
  convention can assign another lab's stain order: when a stain read from
  the file name is wrong, pick the right one. The change holds for that
  image; **Use for N other images** gives the image's stains to every other
  image of the run with the same channel files (for images that are one
  OME-TIFF each, the same channel names in the same order). **Correct
  channel identities…** changes them later. A channel whose stain cannot be
  read (an OME-TIFF channel named "Ch3", say) opens with the rest and reads
  **Not identified** until you pick its stain in its row, or **Skip** it to
  leave it out of the image. When the naming
  convention you picked does not fit the file names, the image opens under
  the one that does, and the convention list shows it.
- **The channel the cilium model reads.** The line under each channel says
  whether the cilium model reads it. Setting **Role** to **Cilium** on a
  channel names it; otherwise the one ARL13B channel is read, or, without
  ARL13B, the only channel carrying a cilium stain. When several channels
  carry cilium stains and none is ARL13B (acetylated tubulin beside
  Smoothened, say), set **Role** to **Cilium** on the one that shows the
  cilia; nothing is found or measured until you do. The other cilium stains
  are measured in every cilium as signals. If you use a trained model,
  check that its input stain matches your images and review the predictions.
- **Pixel size.** Every measurement is in micrometres, so the image needs a
  pixel size. One the image files state is used as read, and the words after
  **Pixel size** say where it came from (**from file**, or **from ImageJ**
  for a TIFF saved from ImageJ or Fiji). Type a value when the files state
  none. A conflict between sources blocks finalizing until you pick one or
  type your own; a small drift between sources does not, and the package
  records which source was used. When the images of a folder state more
  than one pixel size, a tag under the value says how many (**2 sizes in
  folder**); hover over it for the values and how many images are at each.

### 2. Find objects (optional)

With compatible models installed, select them on **Find objects** and click
**Find in this image** or **Find in all images**. Proposals land in the
mask layers for you to correct. Under **Cilium filters**, **min cilium
length** and **max cilium length** set the length span a found cilium must
fall inside (0 and 10 µm by default). A minimum of zero keeps every
detection however short; the maximum always drops detections longer than it.
You can skip this step and draw every mask by hand.

### 3. Draw and correct masks (Masks tab)

With no masks yet, the tab offers **Draw masks by hand** (and **Find
objects** when a model can run). Choose **Cilium** or **Nucleus** as the
target. Click an object to select it and **Edit** it, or click **Add new**
to start a new one; the tools in the palette below then apply (see "Masks
tab tools"). **Save** keeps the edit, **Discard** reverts it. Ctrl+Z undoes.

### 4. Parent links

Further down the Masks tab, **Parent links** records which nucleus each
cilium belongs to. It opens once the cilium mask holds cilia. Click a
cilium, then its nucleus, to link them. **Mark orphan** records that a
cilium has no parent nucleus in the image; **Mark remaining orphan** does
that for every cilium still undecided. **Select next** steps through the
undecided cilia. With nuclei present, **Find links again** suggests the
nearest nucleus for each cilium, and **Accept suggested** takes the
suggestions as your decisions.

### 5. Basal bodies (optional)

**Basal bodies** records where each cilium's base is: **Place point**, or
**Mark not visible**. On an image with a pericentrin channel, **Suggest
points** proposes points for you to review. An image needs no basal-body
records to be finalized. A placed point decides which end of a cilium is its
base; where you place none, measurement uses the base end the cilium model
predicts, and only where the model gives none does it fall back to the
nearer end to the linked nucleus.

### 6. Save, finalize, export (Save for training…)

- **Save draft** saves your in-progress annotation now; edits are also
  saved automatically. **Restore saved draft…** (with the mask tools)
  returns to the saved draft. Drafts are never exported.
- **Finalize sample package** writes the sample package, the form an
  annotated image is exported in. When it is greyed out, the line above it
  names what is missing and where to fix it.
- **Confirm no cilia** appears when the cilium mask is empty: check it when
  the image truly holds no cilia, so it is saved as a confirmed image
  without cilia rather than an unfinished one.
- **No nuclei in this image** appears when cilia are present, a nucleus
  channel is assigned, and the nucleus mask is empty or missing: check it
  when no nucleus lies in the image (the cilia's cells are outside the
  frame). The package records that statement, its empty nucleus mask
  counts as complete, and every cilium is recorded as an orphan. Drawing a
  nucleus withdraws it.
- **Unfinalize sample package** takes a finalized image back to editing.
  The first click arms it; **Confirm unfinalize** carries it out.
- **Export annotations** packs every finalized sample not yet exported into
  `<annotator>_annotated-data_<date>.zip` in the workspace's `exports/`
  folder and offers to open the folder. To bundle again samples already
  exported, open **Advanced** and click **Re-export all finalized
  samples**. Export stays greyed out until your lab's name is in the
  **Lab** field above the button; each exported package records it, and it
  is remembered for later exports.

---

## Masks tab tools

The palette shows the tools that apply to the current target and edit.
Hover a greyed-out tool for the reason it is unavailable.

**Add**

- **Click-add** (`A`): click inside a predicted object to take it into the
  mask. Needs a prediction for the target, or a model set on Find objects.
- **Trace mask** (`T`, cilium only): place points along a cilium; the
  preview turns them into mask pixels.
- **Fit to points** (`C`, nucleus only): click points around a nucleus; a
  closed curve is fitted through them.

**Edit** (inside **Add new** or **Edit**)

- **Brush** (`B`) paints pixels; **Erase** (`E`) clears them.
- **Fill** (`L`, cilium only): fills a closed hole. Nucleus holes are
  filled when the edit is saved.

**Change selected objects**

- **Merge** (`M`): joins two or more selected objects into one. Merged
  cilia keep their pixels and take one id; Merge refuses cilia that do not
  touch (a one-pixel split line between them counts as touching). Nuclei
  are joined by filling the convex hull of their union, so background
  between and around the selected pieces inside that outline becomes part
  of the nucleus; Merge refuses when that outline would cover a nucleus
  you did not select, and names it. Ctrl+Z restores the pieces if the
  outline is not the nucleus you see.
- **Split** (`Shift+M`): separates one selected object into two along a
  line you draw.
- **Delete** (`Del`): removes the selected objects.

---

## Using your own models

See [model registration](README.md#install-from-source) for model locations.
The Watershed method for nuclei needs no trained weights. Cellpose-SAM
nucleus prediction in the Workbench requires a compatible GPU.

## Troubleshooting

- **Workspace or startup problems.** Leave the broken folder as it is,
  including any `.broken-*` or `.corrupt*` names, and save a bug report
  first (below).
- **Reporting a bug.** In **Settings › Diagnostics**, click **Save
  bug-report bundle…** and attach the zip to your report. It holds the
  session log, the CiliaSCOPE version, your operating system, and key
  dependency versions. If that button is greyed out, click **Reveal session
  log** and attach the newest `.log` file.
- **I closed napari mid-annotation.** Open the same run again on the Load
  images tab and click **Restore saved draft…** on the Masks tab.
- **A found cilium disappeared between runs.** Find objects removes found
  cilia whose traced centerline falls outside **min cilium length** and
  **max cilium length** (Find objects › Cilium filters), and the other
  cilium filters can remove small objects too. The max bound allows for the
  up to 8% by which a centerline stepped along pixels overstates a length,
  so a kept cilium can measure slightly outside the span. The span applies
  to what a model finds, not to what you draw.


## Software notices

The CiliaSCOPE source license appears below. The optional nucleus workflow
supports [Cellpose-SAM](https://github.com/MouseLand/cellpose).
CiliaSCOPE adapts trainer routines from [nnU-Net](https://github.com/MIC-DKFZ/nnUNet)
for cilium segmentation and auxiliary prediction. The notices for those
upstream components follow the CiliaSCOPE license.

### CiliaSCOPE

~~~text
MIT License

Copyright (c) 2026 Drivas Lab, University of Pennsylvania

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
~~~

### Cellpose and Cellpose-SAM

~~~text
Copyright © 2020 Howard Hughes Medical Institute

Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:

Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.
Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or other materials provided with the distribution.
Neither the name of HHMI nor the names of its contributors may be used to endorse or promote products derived from this software without specific prior written permission.
THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS “AS IS” AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
~~~

### nnU-Net

~~~text
                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright [2019] [Division of Medical Image Computing, German Cancer Research Center (DKFZ), Heidelberg, Germany]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
~~~
